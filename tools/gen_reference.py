#!/usr/bin/env python3
"""Generate the C test fixtures.

This is a development-only oracle. It is not built, installed, or required to
run the C decoder. It needs numpy and onnxruntime.

Run from the repository root:

    python3 tools/gen_reference.py

The generated files live in tests/fixtures/.
"""

from __future__ import annotations

import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
import morse_audio

try:
    import onnx
except ImportError:  # optional; only needed for the external-data fixture
    onnx = None

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
FULL_MODEL = ROOT / "model.onnx"
FULL_META = ROOT / "model.onnx.json"
NARROW_MODEL = ROOT / "model_narrow.onnx"


def load_meta(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_wav_mono(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.getnframes()
        raw = wav.readframes(frames)
    if width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV width {width}")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return rate, audio.astype(np.float32)


def resample_linear(audio: np.ndarray, source: int, target: int) -> np.ndarray:
    if source == target or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    n = int(round(len(audio) * target / source))
    positions = np.arange(n, dtype=np.float64) * source / target
    left = np.floor(positions).astype(np.int64)
    right = np.minimum(left + 1, len(audio) - 1)
    frac = (positions - left).astype(np.float32)
    return (audio[left] * (1.0 - frac) + audio[right] * frac).astype(np.float32)


def audio_to_spectrogram(audio: np.ndarray, meta: dict) -> np.ndarray:
    fft_length = int(meta["fft_length"])
    hop = int(meta["hop_length"])
    rate = int(meta["sample_rate"])
    min_hz = float(meta["spectrogram_min_freq_hz"])
    max_hz = float(meta["spectrogram_max_freq_hz"])
    expected = int(meta["spectrogram_frequency_bins"])
    quantile = float(meta.get("noise_level_quantile", 0.9))

    start_bin = int(math.ceil(min_hz / (rate / fft_length)))
    stop_bin = int(math.floor(max_hz / (rate / fft_length))) + 1
    if stop_bin - start_bin != expected:
        raise ValueError("frequency bin mismatch")

    pad = fft_length // 2
    padded = np.pad(audio, (pad, pad), mode="reflect")
    window = np.hanning(fft_length + 1)[:-1].astype(np.float32)
    frames = 1 + (len(padded) - fft_length) // hop
    spec = np.empty((frames, expected), dtype=np.float32)
    for f in range(frames):
        frame = padded[f * hop : f * hop + fft_length] * window
        spectrum = np.fft.rfft(frame, n=fft_length)
        spec[f] = np.abs(spectrum[start_bin:stop_bin]).astype(np.float32)

    flat = np.sort(spec.reshape(-1))
    rayleigh = math.sqrt(-2.0 * math.log(1.0 - quantile))
    noise = max(
        float(flat[int(math.floor(quantile * (len(flat) - 1)))]) / rayleigh,
        float(flat[-1]) * 1e-3,
        1e-5,
    )
    return np.log1p(spec / np.float32(noise)).astype(np.float32)


def synth_morse(message: str, frequency: float, rate: int,
                wpm: float = 20.0, amplitude: float = 0.5) -> np.ndarray:
    dot = 1.2 / wpm
    dash = 3.0 * dot
    intra = dot
    inter_char = 3.0 * dot
    inter_word = 7.0 * dot
    table = {"C": "-.-.", "Q": "--.-"}
    chunks: list[np.ndarray] = []
    for wi, word in enumerate(message.split(" ")):
        if wi:
            chunks.append(np.zeros(int(inter_word * rate)))
        for ci, ch in enumerate(word):
            if ci:
                chunks.append(np.zeros(int(inter_char * rate)))
            for si, symbol in enumerate(table[ch]):
                if si:
                    chunks.append(np.zeros(int(intra * rate)))
                duration = dash if symbol == "-" else dot
                n = int(duration * rate)
                t = np.arange(n) / rate
                chunks.append(amplitude * np.sin(2.0 * np.pi * frequency * t))
    audio = np.concatenate(chunks).astype(np.float32)
    lead = np.zeros(int(0.5 * rate), dtype=np.float32)
    tail = np.zeros(int(1.0 * rate), dtype=np.float32)
    return np.concatenate([lead, audio, tail])


def write_wav(path: Path, audio: np.ndarray, rate: int,
              channels: int = 1, bits: int = 16) -> None:
    data = audio
    if channels == 2:
        data = np.stack([audio, 0.6 * audio], axis=1).reshape(-1)
    if bits == 8:
        pcm = np.clip(data * 127.0 + 128.0, 0, 255).astype(np.uint8)
    elif bits == 16:
        pcm = np.clip(data * 32767.0, -32768, 32767).astype("<i2")
    elif bits == 32:
        pcm = np.clip(data * 2147483647.0, -2147483648, 2147483647).astype("<i4")
    else:
        raise ValueError("bad bit depth")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(bits // 8)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


def write_f32(path: Path, array: np.ndarray) -> None:
    array.astype(np.float32).tofile(path)


def make_model_fixtures() -> None:
    cases = [
        ("narrow", NARROW_MODEL, 3),
        ("full", FULL_MODEL, 65),
    ]
    for name, model_path, bins in cases:
        rng = np.random.RandomState(0)
        spec = rng.randn(1, 1, 17, bins).astype(np.float32)
        session = ort.InferenceSession(str(model_path),
                                       providers=["CPUExecutionProvider"])
        logp = session.run(None, {"spectrogram": spec})[0].astype(np.float32)
        write_f32(FIXTURES / f"spec_random_{name}.bin", spec[0, 0])
        write_f32(FIXTURES / f"logp_random_{name}.bin", logp[0])
        print(f"model fixture: {name} {spec.shape} -> {logp.shape}")


def make_audio_fixtures() -> None:
    meta = load_meta(FULL_META)
    rate = int(meta["sample_rate"])
    rng = np.random.RandomState(1)
    t = np.arange(6000) / rate
    audio = (0.3 * np.sin(2.0 * np.pi * 700.0 * t) +
             0.05 * rng.randn(len(t))).astype(np.float32)
    write_f32(FIXTURES / "audio_ref.bin", audio)
    spec = audio_to_spectrogram(audio, meta)
    write_f32(FIXTURES / "spec_ref.bin", spec.reshape(-1))
    write_wav(FIXTURES / "audio_ref.wav", audio, rate, 1, 16)
    _, decoded = read_wav_mono(FIXTURES / "audio_ref.wav")
    write_f32(FIXTURES / "wav_ref_float.bin", decoded)

    t8 = np.arange(8000) / 8000.0
    src8 = (0.4 * np.sin(2.0 * np.pi * 700.0 * t8)).astype(np.float32)
    write_f32(FIXTURES / "audio_8k.bin", src8)
    write_f32(FIXTURES / "res_8k_to_3200.bin",
              resample_linear(src8, 8000, 3200))
    print(f"audio fixture: spec {spec.shape}")


def make_decode_fixtures() -> None:
    cases = {
        "cq_700_3200_mono16.wav": (700.0, 3200, 1, 16),
        "cq_700_3200_mono8.wav": (700.0, 3200, 1, 8),
        "cq_700_3200_mono32.wav": (700.0, 3200, 1, 32),
        "cq_700_8k_mono16.wav": (700.0, 8000, 1, 16),
        "cq_700_44k_mono16.wav": (700.0, 44100, 1, 16),
        "cq_700_48k_stereo16.wav": (700.0, 48000, 2, 16),
        "cq_800_3200_mono16.wav": (800.0, 3200, 1, 16),
        "cq_800_48k_stereo16.wav": (800.0, 48000, 2, 16),
    }
    for name, (frequency, rate, channels, bits) in cases.items():
        audio = synth_morse("CQ CQ", frequency, rate)
        write_wav(FIXTURES / name, audio, rate, channels, bits)
        print(f"decode fixture: {name} {len(audio)} samples")

    write_wav(FIXTURES / "short.wav", np.zeros(100, dtype=np.float32),
              3200, 1, 16)
    write_wav(FIXTURES / "empty.wav", np.zeros(0, dtype=np.float32),
              3200, 1, 16)

    # Longer messages exercise posterior stitching across many windows and
    # sample-rate conversion. The expected transcripts are asserted by
    # tests/test_decode.c.
    long_text = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG"
    long_3200 = morse_audio.synthesize(long_text, sample_rate=3200, wpm=20.0,
                                       tone_hz=700.0, seed=11)
    write_wav(FIXTURES / "message_700_3200_mono16.wav", long_3200, 3200, 1, 16)
    long_8k = morse_audio.synthesize(long_text, sample_rate=8000, wpm=20.0,
                                     tone_hz=700.0, seed=12)
    write_wav(FIXTURES / "message_700_8k_mono16.wav", long_8k, 8000, 1, 16)
    long_noisy = morse_audio.synthesize(long_text, sample_rate=3200, wpm=20.0,
                                        tone_hz=700.0, snr_db=15.0, seed=13)
    write_wav(FIXTURES / "message_700_3200_noisy16.wav", long_noisy, 3200, 1, 16)
    narrow_long = morse_audio.synthesize("CQ CQ DE N0CALL K", sample_rate=3200,
                                         wpm=20.0, tone_hz=800.0, seed=14)
    write_wav(FIXTURES / "message_800_3200_narrow16.wav", narrow_long, 3200, 1, 16)
    print("decode fixture: long messages")

    (FIXTURES / "bad.onnx").write_bytes(b"not an onnx model")
    (FIXTURES / "bad.wav").write_bytes(b"RIFF" + b"\0" * 20)
    (FIXTURES / "bad.json").write_text('{ "chars": [', encoding="utf-8")

    if onnx is not None:
        tensor = onnx.TensorProto()
        tensor.name = "external_weight"
        tensor.data_type = onnx.TensorProto.FLOAT
        tensor.dims.extend([1])
        tensor.data_location = onnx.TensorProto.EXTERNAL
        entry = onnx.StringStringEntryProto()
        entry.key = "location"
        entry.value = "weights.bin"
        tensor.external_data.append(entry)
        graph = onnx.helper.make_graph(
            [],
            "external_graph",
            [],
            [onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1])],
            [tensor],
        )
        model = onnx.helper.make_model(
            graph, opset_imports=[onnx.helper.make_opsetid("", 18)]
        )
        onnx.save(model, str(FIXTURES / "external.onnx"))


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    make_model_fixtures()
    make_audio_fixtures()
    make_decode_fixtures()


if __name__ == "__main__":
    main()
