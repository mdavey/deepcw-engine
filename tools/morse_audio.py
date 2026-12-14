#!/usr/bin/env python3
"""Synthesize CW (Morse) audio for DeepCW test corpora.

This is a development helper only. It needs NumPy but is not used by the C
build or by the decoder at run time.

The timing model follows normal CW practice: one dit is ``1.2 / WPM`` seconds,
dashes are three dits, gaps inside a character are one dit, character gaps are
three dits and word gaps are seven dits. Tone edges use a raised-cosine rise
and fall, and optional Gaussian jitter makes the keying less mechanical.

The generator was inspired by the corpus synthesizer in
https://github.com/1-800-BAD-CODE/morsecodetoolkit (Apache-2.0).
"""

from __future__ import annotations

import math
import random
import wave
from pathlib import Path

import numpy as np

MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
    "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ",": "--..--", ".": ".-.-.-", "/": "-..-.", "?": "..--..",
}

SUPPORTED = set(MORSE) | {" "}


def check_text(text: str) -> str:
    text = " ".join(text.upper().split())
    bad = sorted(set(text) - SUPPORTED)
    if bad:
        raise ValueError(f"unsupported characters: {''.join(bad)!r}")
    return text


def _tone(rate: int, frequency: float, samples: int, rise: int,
          rng: random.Random) -> np.ndarray:
    phase = rng.random() * 2.0 * math.pi
    t = np.arange(samples, dtype=np.float64) / rate
    audio = np.sin(2.0 * math.pi * frequency * t + phase).astype(np.float32)
    if rise > 0 and 2 * rise < samples:
        window = np.hanning(2 * rise).astype(np.float32)
        audio[:rise] *= window[:rise]
        audio[-rise:] *= window[-rise:]
    return audio


def synthesize(text: str, sample_rate: int = 3200, wpm: float = 20.0,
               tone_hz: float = 700.0, jitter: float = 0.08,
               amplitude: float = 0.5, lead_s: float = 0.5,
               tail_s: float = 1.0, snr_db: float | None = None,
               frequency_offset_hz: float = 0.0,
               fade_hz: float = 0.0, fade_depth: float = 0.0,
               seed: int = 1) -> np.ndarray:
    """Return mono float32 audio in [-1, 1] for ``text``."""
    text = check_text(text)
    rng = random.Random(seed)
    dot = 1.2 / wpm
    rate = sample_rate
    chunks: list[np.ndarray] = []

    def silence(seconds: float) -> None:
        chunks.append(np.zeros(int(round(seconds * rate)), dtype=np.float32))

    def key(duration: float) -> None:
        samples = int(round(duration * rate))
        rise = min(int(round(0.006 * rate)), samples // 2)
        chunks.append(amplitude * _tone(rate, tone_hz + frequency_offset_hz,
                                        samples, rise, rng))

    for word_index, word in enumerate(text.split(" ")):
        if word_index:
            silence(7.0 * dot)
        for char_index, char in enumerate(word):
            if char_index:
                silence(3.0 * dot)
            for symbol_index, symbol in enumerate(MORSE[char]):
                if symbol_index:
                    silence(dot)
                mean = dot * (3.0 if symbol == "-" else 1.0)
                duration = max(0.01, rng.gauss(mean, mean * jitter))
                key(duration)

    audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    audio = np.concatenate([np.zeros(int(round(lead_s * rate)), np.float32),
                            audio,
                            np.zeros(int(round(tail_s * rate)), np.float32)])
    if fade_hz > 0.0 and len(audio) > 0:
        t = np.arange(len(audio), dtype=np.float64) / rate
        envelope = 1.0 - fade_depth * (0.5 + 0.5 * np.sin(2.0 * math.pi * fade_hz * t))
        audio = (audio * envelope).astype(np.float32)
    if snr_db is not None and len(audio) > 0:
        signal_rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        if signal_rms > 0.0:
            noise_rng = np.random.RandomState(seed & 0x7FFFFFFF)
            noise = noise_rng.randn(len(audio)).astype(np.float32)
            # Mild low-pass shaping: white noise alone is harsher than most
            # receiver/AGC noise, but still exercises the decoder's frontend.
            noise = np.convolve(noise, np.ones(9, np.float32) / 9.0,
                                mode="same").astype(np.float32)
            noise_rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
            target = signal_rms / (10.0 ** (snr_db / 20.0))
            if noise_rms > 0.0:
                noise *= target / noise_rms
                audio = audio + noise
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = 3200,
              bits: int = 16, channels: int = 1) -> None:
    """Write mono float audio as a PCM WAV, optionally duplicating channels."""
    if channels < 1:
        raise ValueError("channels must be positive")
    data = np.repeat(audio[:, None], channels, axis=1).reshape(-1) if channels > 1 else audio
    if bits == 8:
        pcm = np.clip(data * 127.0 + 128.0, 0, 255).astype(np.uint8)
    elif bits == 16:
        pcm = np.clip(data * 32767.0, -32768, 32767).astype("<i2")
    elif bits == 32:
        pcm = np.clip(data * 2147483647.0, -2147483648, 2147483647).astype("<i4")
    else:
        raise ValueError("supported bit depths are 8, 16 and 32")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(bits // 8)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def read_wav_mono(path: str | Path) -> tuple[int, np.ndarray]:
    """Read a PCM WAV and return (sample_rate, mono float32)."""
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    if width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported PCM sample width {width}")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return sample_rate, audio.astype(np.float32, copy=False)
