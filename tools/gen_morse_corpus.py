#!/usr/bin/env python3
"""Generate a CW test corpus with a ground-truth manifest.

Development helper only; it needs NumPy but is unrelated to the C build.

Examples:

    # One clean message at 20 WPM, 700 Hz.
    python3 tools/gen_morse_corpus.py --out /tmp/corpus --text "CQ CQ DE N0CALL K"

    # A small sweep: 3 messages x 2 speeds x 3 tones, with noise on half.
    python3 tools/gen_morse_corpus.py --out /tmp/corpus \
        --text-file messages.txt --wpm 15:30 --tone-hz 600:800 \
        --snr-db 6:30 --variants 6

The manifest is ``manifest.json`` and each entry contains the decoded text,
the synthesis parameters, and the WAV path. ``tools/score_corpus.py`` can
decode the corpus with the C CLI and report character/word error rates.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import morse_audio


def parse_range(text: str, kind=float):
    """Parse ``value`` or ``min:max`` (inclusive) into a two-tuple."""
    text = text.strip()
    if ":" in text:
        lo, hi = text.split(":", 1)
        return kind(lo), kind(hi)
    value = kind(text)
    return value, value


def draw(rng: random.Random, bounds):
    lo, hi = bounds
    if lo == hi:
        return lo
    return rng.uniform(lo, hi)


def load_texts(args) -> list[str]:
    texts: list[str] = list(args.text)
    for path_str in args.text_file:
        path = Path(path_str)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    texts.append(line)
    if not texts:
        raise SystemExit("no messages: use --text or --text-file")
    return [morse_audio.check_text(t) for t in texts]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate synthetic CW WAVs plus a ground-truth manifest.")
    parser.add_argument("--out", required=True, type=Path,
                        help="output directory")
    parser.add_argument("--text", action="append", default=[],
                        help="message to synthesize (repeatable)")
    parser.add_argument("--text-file", action="append", default=[],
                        help="file with one message per line (repeatable)")
    parser.add_argument("--sample-rate", type=int, default=3200)
    parser.add_argument("--wpm", default="20", help="WPM or MIN:MAX")
    parser.add_argument("--tone-hz", default="700", help="tone or MIN:MAX")
    parser.add_argument("--frequency-offset-hz", default="0",
                        help="tuning error or MIN:MAX")
    parser.add_argument("--jitter", default="0.08",
                        help="keying jitter fraction or MIN:MAX")
    parser.add_argument("--snr-db", default=None,
                        help="signal/noise in dB or MIN:MAX; omit for clean")
    parser.add_argument("--fade-hz", default="0", help="QSB fade rate or MIN:MAX")
    parser.add_argument("--fade-depth", default="0", help="fade depth 0..1 or MIN:MAX")
    parser.add_argument("--lead-ms", type=int, default=500)
    parser.add_argument("--tail-ms", type=int, default=1000)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--bits", type=int, default=16, choices=[8, 16, 32])
    parser.add_argument("--variants", type=int, default=1,
                        help="random parameter draws per message")
    parser.add_argument("--append", action="store_true",
                        help="append to an existing manifest and continue numbering")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    texts = load_texts(args)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    manifest = []
    if args.append and (args.out / "manifest.json").exists():
        with (args.out / "manifest.json").open("r", encoding="utf-8") as f:
            manifest = json.load(f)

    wpm_bounds = parse_range(args.wpm)
    tone_bounds = parse_range(args.tone_hz)
    offset_bounds = parse_range(args.frequency_offset_hz)
    jitter_bounds = parse_range(args.jitter)
    snr_bounds = parse_range(args.snr_db) if args.snr_db is not None else None
    fade_hz_bounds = parse_range(args.fade_hz)
    fade_depth_bounds = parse_range(args.fade_depth)

    index = len(manifest)
    for text in texts:
        for _ in range(args.variants):
            wpm = draw(rng, wpm_bounds)
            tone_hz = draw(rng, tone_bounds)
            offset_hz = draw(rng, offset_bounds)
            jitter = draw(rng, jitter_bounds)
            snr_db = draw(rng, snr_bounds) if snr_bounds else None
            fade_hz = draw(rng, fade_hz_bounds)
            fade_depth = draw(rng, fade_depth_bounds)
            audio = morse_audio.synthesize(
                text,
                sample_rate=args.sample_rate,
                wpm=wpm,
                tone_hz=tone_hz,
                jitter=jitter,
                snr_db=snr_db,
                frequency_offset_hz=offset_hz,
                fade_hz=fade_hz,
                fade_depth=fade_depth,
                seed=args.seed * 1000003 + index,
            )
            name = f"audio_{index:03d}.wav"
            morse_audio.write_wav(args.out / name, audio,
                                  sample_rate=args.sample_rate,
                                  bits=args.bits, channels=args.channels)
            manifest.append({
                "file": name,
                "text": text,
                "sample_rate": args.sample_rate,
                "wpm": round(wpm, 3),
                "tone_hz": round(tone_hz, 3),
                "frequency_offset_hz": round(offset_hz, 3),
                "jitter": round(jitter, 4),
                "snr_db": None if snr_db is None else round(snr_db, 3),
                "fade_hz": round(fade_hz, 3),
                "fade_depth": round(fade_depth, 3),
                "channels": args.channels,
                "bits": args.bits,
                "duration_s": round(len(audio) / args.sample_rate, 3),
            })
            snr_label = "clean" if snr_db is None else f"{snr_db:5.1f} dB"
            print(f"{name}: {len(audio) / args.sample_rate:7.2f}s  "
                  f"{wpm:5.1f} WPM  {tone_hz:6.1f} Hz  SNR {snr_label}")
            index += 1

    with (args.out / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"wrote {len(manifest)} files and manifest.json to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
