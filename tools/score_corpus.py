#!/usr/bin/env python3
"""Decode a generated corpus and report character/word error rates.

Development tool only. Typical use:

    python3 tools/gen_morse_corpus.py --out /tmp/corpus \
        --text "CQ CQ DE N0CALL K" --variants 5 --snr-db 6:30
    python3 tools/score_corpus.py --corpus /tmp/corpus --jobs 4

To compare the C decoder against the original Python/ONNX Runtime reference
(requires a Python environment with numpy and onnxruntime):

    python3 tools/score_corpus.py --corpus /tmp/corpus \
        --reference tools/reference_decode.py

The manifest must contain one object per audio file with ``file`` and ``text``
keys, as written by ``tools/gen_morse_corpus.py``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def normalize(text: str) -> str:
    return " ".join(text.upper().split())


def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, 1):
        current = [i]
        for j, item_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (item_a != item_b)))
        previous = current
    return previous[-1]


def run(command: list[str]) -> tuple[str, str, int]:
    result = subprocess.run(command, capture_output=True, text=True)
    return result.stdout.strip(), result.stderr.strip(), result.returncode


def score(got: str, expected: str) -> tuple[float, float]:
    got, expected = normalize(got), normalize(expected)
    cer = edit_distance(got, expected) / max(1, len(expected))
    wer = edit_distance(got.split(), expected.split()) / max(1, len(expected.split()))
    return cer, wer


def decode_entry(args, entry: dict) -> dict:
    wav = args.corpus / entry["file"]
    expected = normalize(entry["text"])
    c_text, c_err, c_rc = run([args.decoder, "--model", args.model,
                               "--metadata", args.metadata, "--wav", str(wav)])
    c_text = normalize(c_text)
    c_cer, c_wer = score(c_text, expected)
    row = {
        "file": entry["file"],
        "expected": expected,
        "c": c_text,
        "c_cer": c_cer,
        "c_wer": c_wer,
        "c_rc": c_rc,
        "c_stderr": c_err,
    }
    if args.reference is not None:
        ref_text, ref_err, ref_rc = run([args.python, str(args.reference),
                                         "--model", args.model,
                                         "--metadata", args.metadata,
                                         "--wav", str(wav)])
        ref_text = normalize(ref_text)
        ref_cer, ref_wer = score(ref_text, expected)
        row.update({"reference": ref_text, "ref_cer": ref_cer,
                    "ref_wer": ref_wer, "ref_rc": ref_rc,
                    "ref_stderr": ref_err})
    return row


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Decode a CW corpus and score it against the manifest.")
    parser.add_argument("--corpus", default="build/corpus", type=Path)
    parser.add_argument("--manifest", type=Path,
                        help="default: <corpus>/manifest.json")
    parser.add_argument("--decoder", default=str(ROOT / "build/deepcw-decode"))
    parser.add_argument("--model", default=str(ROOT / "model.onnx"))
    parser.add_argument("--metadata", default=str(ROOT / "model.onnx.json"))
    parser.add_argument("--reference", type=Path,
                        help="optional Python reference decoder to compare with")
    parser.add_argument("--python", default=sys.executable,
                        help="interpreter for --reference")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel decoder processes (default 1)")
    parser.add_argument("--max-cer", type=float, default=None,
                        help="exit nonzero if mean CER exceeds this")
    parser.add_argument("--max-wer", type=float, default=None,
                        help="exit nonzero if mean WER exceeds this")
    parser.add_argument("--require-exact", action="store_true",
                        help="exit nonzero if any transcript differs")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--json", type=Path, help="write detailed results")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    manifest_path = args.manifest or args.corpus / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        results = list(executor.map(lambda entry: decode_entry(args, entry),
                                    manifest))

    mismatches = 0
    c_vs_ref = 0
    for entry, row in zip(manifest, results):
        expected = row["expected"]
        if row["c"] != expected:
            mismatches += 1
        if args.reference is not None and row["c"] != row["reference"]:
            c_vs_ref += 1
        if args.verbose or row["c"] != expected:
            print(f"{entry['file']}  expected {expected!r}")
            print(f"  C  CER {row['c_cer']:.3f}  {row['c']!r}")
            if args.reference is not None:
                print(f"  REF CER {row['ref_cer']:.3f}  {row['reference']!r}")
                if row["c"] != row["reference"]:
                    print("  *** C and reference differ ***")
                if row["ref_rc"] != 0:
                    print(f"  REF failed ({row['ref_rc']}): {row['ref_stderr']}")
            if row["c_rc"] != 0:
                print(f"  C failed ({row['c_rc']}): {row['c_stderr']}")

    mean_c_cer = sum(r["c_cer"] for r in results) / max(1, len(results))
    mean_c_wer = sum(r["c_wer"] for r in results) / max(1, len(results))
    print(f"\n{len(results)} files: C exact {len(results) - mismatches}/{len(results)}"
          f"  mean CER {mean_c_cer:.4f}  mean WER {mean_c_wer:.4f}")
    if args.reference is not None:
        ref_mismatches = sum(1 for r in results if r["reference"] != r["expected"])
        mean_ref_cer = sum(r["ref_cer"] for r in results) / max(1, len(results))
        mean_ref_wer = sum(r["ref_wer"] for r in results) / max(1, len(results))
        print(f"{len(results)} files: REF exact {len(results) - ref_mismatches}/{len(results)}"
              f"  mean CER {mean_ref_cer:.4f}  mean WER {mean_ref_wer:.4f}"
              f"  C/REF disagree {c_vs_ref}")

    summary = {"files": len(results),
               "c_exact": len(results) - mismatches,
               "c_mean_cer": mean_c_cer,
               "c_mean_wer": mean_c_wer}
    if args.reference is not None:
        summary.update({"ref_exact": len(results) - ref_mismatches,
                        "ref_mean_cer": mean_ref_cer,
                        "ref_mean_wer": mean_ref_wer,
                        "c_ref_disagree": c_vs_ref})
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with args.json.open("w", encoding="utf-8") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)
            f.write("\n")

    failed = False
    if args.max_cer is not None and mean_c_cer > args.max_cer:
        failed = True
    if args.max_wer is not None and mean_c_wer > args.max_wer:
        failed = True
    if args.require_exact and mismatches:
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
