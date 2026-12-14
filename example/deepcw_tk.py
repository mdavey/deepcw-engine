#!/usr/bin/env python3
"""Live DeepCW Morse decoder: PortAudio input -> libdeepcw (ctypes) -> Tkinter.

This is a deliberately small example. It uses nothing outside the Python
standard library: PortAudio and the C decoder are both loaded with ctypes.

First build the shared library (the project's static libdeepcw.a cannot be
loaded by ctypes):

    make -C example

Then list input devices and run:

    python3 example/deepcw_tk.py --list-devices
    python3 example/deepcw_tk.py

Audio is captured as float32 at the device's default rate and fed to
deepcw_feed() in 20 ms blocks. Any source rate and channel count works: the
decoder resamples and downmixes internally. Press Stop to finalize the stream
and flush the decoder's tail; Start begins a fresh stream with the model still
loaded.

Above the transcript, a small waterfall shows the live spectrum from 0 to
1600 Hz with the expected CW tone highlighted (800 Hz +/- 50 Hz by default).
Each column is 100 ms and the newest column is on the right.

When text resumes after 10 seconds or more without a decode, the transcript
starts it on a new line so separate messages are easier to tell apart.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import NamedTuple

import tkinter as tk
from tkinter import messagebox, ttk

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

PA_INPUT_OVERFLOWED = -9981  # a block was dropped by the host API; not fatal
PA_FLOAT32 = 0x00000001

# Waterfall display: 0..1600 Hz, a column every 100 ms, newest on the right.
SPECTRUM_FMAX = 1600.0
SPECTRUM_BINS = 65
SPECTRUM_INTERVAL = 0.1
SPECTRUM_COL_W = 6
SPECTRUM_MAX_COLS = 120
TONE_HALF_WIDTH = 50.0

# Start decoded text on a new line after this long with no text at all.
TEXT_GAP_SECONDS = 10.0

# Level colours, from silence to a strong signal (roughly "inferno").
_PALETTE_STOPS = [
    (0.00, (3, 3, 10)),
    (0.20, (25, 8, 60)),
    (0.40, (85, 15, 109)),
    (0.60, (187, 55, 84)),
    (0.75, (249, 142, 9)),
    (0.88, (252, 220, 60)),
    (1.00, (255, 255, 230)),
]


def _make_palette(size: int = 64) -> list[str]:
    palette = []
    for i in range(size):
        t = i / (size - 1)
        for (t0, c0), (t1, c1) in zip(_PALETTE_STOPS, _PALETTE_STOPS[1:]):
            if t <= t1:
                f = (t - t0) / (t1 - t0)
                rgb = tuple(round(a + (b - a) * f) for a, b in zip(c0, c1))
                palette.append("#%02x%02x%02x" % rgb)
                break
    return palette


SPECTRUM_PALETTE = _make_palette()



# ---------------------------------------------------------------------------
# PortAudio (the blocking subset: open an input stream, read, close)
# ---------------------------------------------------------------------------

class PaDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("structVersion", ctypes.c_int),
        ("name", ctypes.c_char_p),
        ("hostApi", ctypes.c_int),
        ("maxInputChannels", ctypes.c_int),
        ("maxOutputChannels", ctypes.c_int),
        ("defaultLowInputLatency", ctypes.c_double),
        ("defaultLowOutputLatency", ctypes.c_double),
        ("defaultHighInputLatency", ctypes.c_double),
        ("defaultHighOutputLatency", ctypes.c_double),
        ("defaultSampleRate", ctypes.c_double),
    ]


class PaHostApiInfo(ctypes.Structure):
    _fields_ = [
        ("structVersion", ctypes.c_int),
        ("type", ctypes.c_int),
        ("name", ctypes.c_char_p),
        ("deviceCount", ctypes.c_int),
        ("defaultInputDevice", ctypes.c_int),
        ("defaultOutputDevice", ctypes.c_int),
    ]


class PaStreamParameters(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int),
        ("channelCount", ctypes.c_int),
        ("sampleFormat", ctypes.c_ulong),
        ("suggestedLatency", ctypes.c_double),
        ("hostApiSpecificStreamInfo", ctypes.c_void_p),
    ]


class Device(NamedTuple):
    index: int
    name: str
    host_api: str
    max_input_channels: int
    default_sample_rate: float
    low_input_latency: float


class PortAudio:
    """Minimal ctypes binding for PortAudio."""

    def __init__(self) -> None:
        soname = ctypes.util.find_library("portaudio")
        if soname is None:
            raise RuntimeError(
                "PortAudio not found; install it first "
                "(Debian/Ubuntu: libportaudio2, Fedora: portaudio)"
            )
        self.lib = ctypes.CDLL(soname)
        self._bind()
        self.initialized = False

    def _bind(self) -> None:
        lib = self.lib
        lib.Pa_Initialize.argtypes = []
        lib.Pa_Initialize.restype = ctypes.c_int
        lib.Pa_Terminate.argtypes = []
        lib.Pa_Terminate.restype = ctypes.c_int
        lib.Pa_GetErrorText.argtypes = [ctypes.c_int]
        lib.Pa_GetErrorText.restype = ctypes.c_char_p
        lib.Pa_GetVersionText.argtypes = []
        lib.Pa_GetVersionText.restype = ctypes.c_char_p
        lib.Pa_GetDeviceCount.argtypes = []
        lib.Pa_GetDeviceCount.restype = ctypes.c_int
        lib.Pa_GetDeviceInfo.argtypes = [ctypes.c_int]
        lib.Pa_GetDeviceInfo.restype = ctypes.POINTER(PaDeviceInfo)
        lib.Pa_GetHostApiInfo.argtypes = [ctypes.c_int]
        lib.Pa_GetHostApiInfo.restype = ctypes.POINTER(PaHostApiInfo)
        lib.Pa_GetDefaultInputDevice.argtypes = []
        lib.Pa_GetDefaultInputDevice.restype = ctypes.c_int
        lib.Pa_OpenStream.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(PaStreamParameters),
            ctypes.c_void_p,   # output parameters (none)
            ctypes.c_double,   # sample rate
            ctypes.c_ulong,    # frames per buffer
            ctypes.c_ulong,    # stream flags
            ctypes.c_void_p,   # callback; NULL selects blocking read mode
            ctypes.c_void_p,   # user data
        ]
        lib.Pa_OpenStream.restype = ctypes.c_int
        lib.Pa_StartStream.argtypes = [ctypes.c_void_p]
        lib.Pa_StartStream.restype = ctypes.c_int
        lib.Pa_StopStream.argtypes = [ctypes.c_void_p]
        lib.Pa_StopStream.restype = ctypes.c_int
        lib.Pa_CloseStream.argtypes = [ctypes.c_void_p]
        lib.Pa_CloseStream.restype = ctypes.c_int
        lib.Pa_ReadStream.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        lib.Pa_ReadStream.restype = ctypes.c_int

    def error_text(self, code: int) -> str:
        raw = self.lib.Pa_GetErrorText(code)
        return raw.decode("utf-8", "replace") if raw else f"error {code}"

    def check(self, code: int, what: str) -> None:
        if code < 0:
            raise RuntimeError(f"{what}: {self.error_text(code)} ({code})")

    def initialize(self) -> None:
        if not self.initialized:
            self.check(self.lib.Pa_Initialize(), "Pa_Initialize")
            self.initialized = True

    def terminate(self) -> None:
        if self.initialized:
            self.lib.Pa_Terminate()
            self.initialized = False

    def version(self) -> str:
        raw = self.lib.Pa_GetVersionText()
        return raw.decode("utf-8", "replace") if raw else "unknown"

    def default_input_device(self) -> int:
        return int(self.lib.Pa_GetDefaultInputDevice())

    def device(self, index: int) -> Device | None:
        info = self.lib.Pa_GetDeviceInfo(index)
        if not info:
            return None
        d = info.contents
        host = self.lib.Pa_GetHostApiInfo(d.hostApi)
        host_name = ""
        if host:
            raw = host.contents.name
            host_name = raw.decode("utf-8", "replace") if raw else ""
        return Device(
            index=index,
            name=(d.name or b"?").decode("utf-8", "replace"),
            host_api=host_name,
            max_input_channels=int(d.maxInputChannels),
            default_sample_rate=float(d.defaultSampleRate),
            low_input_latency=float(d.defaultLowInputLatency),
        )

    def devices(self) -> list[Device]:
        result = []
        for index in range(int(self.lib.Pa_GetDeviceCount())):
            dev = self.device(index)
            if dev is not None:
                result.append(dev)
        return result


class AudioStream:
    """A float32 input stream opened in PortAudio's blocking read mode."""

    def __init__(self, pa: PortAudio, device: Device, channels: int,
                 rate: int, frames_per_buffer: int) -> None:
        self.pa = pa
        self.channels = channels
        self.rate = rate
        self.frames_per_buffer = frames_per_buffer
        self.handle = ctypes.c_void_p()

        latency = device.low_input_latency
        if not 0.0 < latency < 0.5:
            latency = 0.05
        params = PaStreamParameters(
            device=device.index,
            channelCount=channels,
            sampleFormat=PA_FLOAT32,
            suggestedLatency=latency,
            hostApiSpecificStreamInfo=None,
        )
        code = pa.lib.Pa_OpenStream(
            ctypes.byref(self.handle),
            ctypes.byref(params),
            None,                      # no output parameters
            float(rate),
            frames_per_buffer,
            0,                         # paNoFlag
            None,                      # NULL callback -> blocking read
            None,
        )
        if code < 0:
            raise RuntimeError(
                f"cannot open {device.name!r} at {rate} Hz, {channels} ch: "
                f"{pa.error_text(code)}"
            )

    def start(self) -> None:
        self.pa.check(self.pa.lib.Pa_StartStream(self.handle), "Pa_StartStream")

    def read_block(self):
        """Read one block. Returns a ctypes float array, or None on overflow."""
        count = self.frames_per_buffer * self.channels
        buf = (ctypes.c_float * count)()
        code = self.pa.lib.Pa_ReadStream(self.handle, buf, self.frames_per_buffer)
        if code == PA_INPUT_OVERFLOWED:
            return None
        if code < 0:
            raise RuntimeError(f"Pa_ReadStream: {self.pa.error_text(code)}")
        return buf

    def close(self) -> None:
        if not self.handle.value:
            return
        self.pa.lib.Pa_StopStream(self.handle)
        self.pa.lib.Pa_CloseStream(self.handle)
        self.handle = ctypes.c_void_p()


# ---------------------------------------------------------------------------
# libdeepcw (the C streaming API)
# ---------------------------------------------------------------------------

TEXT_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_void_p)


class DeepCW:
    """ctypes wrapper for include/deepcw.h."""

    def __init__(self, library_path: Path) -> None:
        self.lib = ctypes.CDLL(str(library_path))
        lib = self.lib
        lib.deepcw_decoder_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t
        ]
        lib.deepcw_decoder_create.restype = ctypes.c_void_p
        lib.deepcw_decoder_destroy.argtypes = [ctypes.c_void_p]
        lib.deepcw_decoder_destroy.restype = None
        lib.deepcw_decoder_reset.argtypes = [ctypes.c_void_p]
        lib.deepcw_decoder_reset.restype = None
        lib.deepcw_feed.argtypes = [
            ctypes.c_void_p,                 # decoder
            ctypes.POINTER(ctypes.c_float),  # interleaved samples, or NULL
            ctypes.c_size_t,                 # frames
            ctypes.c_int,                    # source rate
            ctypes.c_int,                    # channels
            ctypes.c_int,                    # final
            TEXT_CALLBACK,                   # on_text
            ctypes.c_void_p,                 # user
            ctypes.c_char_p,                 # err
            ctypes.c_size_t,                 # err_len
        ]
        lib.deepcw_feed.restype = ctypes.c_int
        lib.deepcw_transcript.argtypes = [ctypes.c_void_p]
        lib.deepcw_transcript.restype = ctypes.c_char_p

    def create(self, model: Path, metadata: Path) -> int:
        err = ctypes.create_string_buffer(1024)
        decoder = self.lib.deepcw_decoder_create(
            os.fsencode(str(model)), os.fsencode(str(metadata)), err, len(err)
        )
        if not decoder:
            raise RuntimeError(err.value.decode("utf-8", "replace"))
        return decoder

    def destroy(self, decoder: int) -> None:
        self.lib.deepcw_decoder_destroy(decoder)

    def reset(self, decoder: int) -> None:
        self.lib.deepcw_decoder_reset(decoder)

    def feed(self, decoder: int, samples, frames: int, rate: int,
             channels: int, final: bool, on_text) -> None:
        err = ctypes.create_string_buffer(1024)
        code = self.lib.deepcw_feed(
            decoder,
            samples,
            frames,
            rate,
            channels,
            int(bool(final)),
            on_text,
            None,
            err,
            len(err),
        )
        if code != 0:
            raise RuntimeError(err.value.decode("utf-8", "replace"))

    def transcript(self, decoder: int) -> str:
        raw = self.lib.deepcw_transcript(decoder)
        return raw.decode("utf-8", "replace") if raw else ""


# ---------------------------------------------------------------------------
# Worker threads
# ---------------------------------------------------------------------------

def block_level(block) -> float:
    """Map the block's peak amplitude to 0..1 on a -60..0 dBFS scale."""
    step = max(1, len(block) // 256)
    peak = 0.0
    for i in range(0, len(block), step):
        value = abs(block[i])
        if value > peak:
            peak = value
    if peak <= 1e-6:
        return 0.0
    return max(0.0, min(1.0, (20.0 * math.log10(peak) + 60.0) / 60.0))


def level_color(db: float) -> str:
    """Map a dBFS value to a colour in the waterfall palette."""
    norm = (db + 80.0) / 80.0
    index = int(max(0.0, min(1.0, norm)) * (len(SPECTRUM_PALETTE) - 1))
    return SPECTRUM_PALETTE[index]


def downmix(block, channels: int) -> list[float]:
    if channels == 1:
        return list(block)
    return [sum(block[i:i + channels]) / channels
            for i in range(0, len(block), channels)]


class SpectrumAnalyzer:
    """Tiny pure-Python spectrum analyser for the waterfall.

    The audio is box-averaged down to about 5.5 kHz, Hann-windowed, and
    evaluated with a Goertzel filter at 65 frequencies from 0 to 1600 Hz.
    A 256-sample window gives ~20 Hz resolution, plenty for a live CW display.
    """

    WINDOW = 256

    def __init__(self, rate: int) -> None:
        # Box decimation acts as a crude low-pass filter; with 8x at 44.1 kHz
        # the first null is at 5.5 kHz, well above the displayed 1.6 kHz.
        self.decim = max(1, int(round(rate / 5500.0)))
        self.eff_rate = rate / self.decim
        self.max_samples = self.WINDOW * self.decim
        self.buffer: list[float] = []
        self.freqs = [i * SPECTRUM_FMAX / (SPECTRUM_BINS - 1)
                      for i in range(SPECTRUM_BINS)]
        self.coeffs = [2.0 * math.cos(2.0 * math.pi * f / self.eff_rate)
                       for f in self.freqs]
        self.window = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / self.WINDOW)
                       for i in range(self.WINDOW)]
        self.window_sum = sum(self.window)

    def add(self, mono) -> None:
        self.buffer.extend(mono)
        excess = len(self.buffer) - self.max_samples
        if excess > 0:
            del self.buffer[:excess]

    def ready(self) -> bool:
        return len(self.buffer) >= self.max_samples

    def analyse(self) -> list[float]:
        decim = self.decim
        raw = self.buffer
        samples = [sum(raw[i:i + decim]) / decim
                   for i in range(0, len(raw) - decim + 1, decim)]
        samples = samples[-self.WINDOW:]
        windowed = [samples[i] * self.window[i] for i in range(self.WINDOW)]

        levels = []
        for coeff in self.coeffs:
            s1 = s2 = 0.0
            for sample in windowed:
                s0 = sample + coeff * s1 - s2
                s2 = s1
                s1 = s0
            power = s1 * s1 + s2 * s2 - coeff * s1 * s2
            amplitude = 2.0 * math.sqrt(max(0.0, power)) / self.window_sum
            levels.append(20.0 * math.log10(amplitude + 1e-12))
        return levels


class SpectrumThread(threading.Thread):
    """Computes one waterfall column every SPECTRUM_INTERVAL seconds."""

    def __init__(self, rate: int, channels: int, audio_q: queue.Queue,
                 ui_q: queue.Queue) -> None:
        super().__init__(name="deepcw-spectrum", daemon=True)
        self.rate = rate
        self.channels = channels
        self.audio_q = audio_q
        self.ui_q = ui_q
        self.interval_samples = max(1, int(rate * SPECTRUM_INTERVAL))

    def run(self) -> None:
        try:
            analyzer = SpectrumAnalyzer(self.rate)
            pending = 0
            while True:
                block = self.audio_q.get()
                if block is None:
                    break
                mono = downmix(block, self.channels)
                analyzer.add(mono)
                pending += len(mono)
                if pending >= self.interval_samples and analyzer.ready():
                    pending = 0
                    self.ui_q.put(("spectrum", analyzer.analyse()))
        except Exception as exc:  # keep decoding even if the display fails
            self.ui_q.put(("spectrum_error", str(exc)))



class CaptureThread(threading.Thread):
    """Reads PortAudio blocks and queues them for the decoder thread."""

    def __init__(self, stream: AudioStream, audio_q: queue.Queue,
                 spec_q: queue.Queue, ui_q: queue.Queue,
                 stop_event: threading.Event) -> None:
        super().__init__(name="portaudio-capture", daemon=True)
        self.stream = stream
        self.audio_q = audio_q
        self.spec_q = spec_q
        self.ui_q = ui_q
        self.stop_event = stop_event
        self.level = 0.0

    def run(self) -> None:
        try:
            self.stream.start()
            while not self.stop_event.is_set():
                block = self.stream.read_block()
                if block is None:
                    continue  # host API overflow: a block was lost, keep going
                self.level = block_level(block)
                self._put_block(block)
        except Exception as exc:  # reported on the Tk thread
            self.ui_q.put(("error", f"audio input: {exc}"))
        finally:
            self.level = 0.0
            try:
                self.stream.close()
            except Exception as exc:
                self.ui_q.put(("error", f"audio close: {exc}"))
            # Discard any remaining capture and tell the workers to finish.
            self._drain(self.audio_q)
            self.audio_q.put(None)
            self._drain(self.spec_q)
            self.spec_q.put(None)

    def _put_block(self, block) -> None:
        try:
            self.audio_q.put_nowait(block)
        except queue.Full:
            # The decoder is behind: drop the oldest audio and keep the newest.
            try:
                self.audio_q.get_nowait()
                self.audio_q.put_nowait(block)
            except (queue.Empty, queue.Full):
                pass
        try:
            self.spec_q.put_nowait(block)
        except queue.Full:
            pass  # the display can skip a stale column

    @staticmethod
    def _drain(q: queue.Queue) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break


class DecodeThread(threading.Thread):
    """Feeds queued audio to deepcw_feed() and finalizes on the sentinel."""

    def __init__(self, engine: DeepCW, decoder: int, rate: int, channels: int,
                 audio_q: queue.Queue, ui_q: queue.Queue, on_text) -> None:
        super().__init__(name="deepcw-decode", daemon=True)
        self.engine = engine
        self.decoder = decoder
        self.rate = rate
        self.channels = channels
        self.audio_q = audio_q
        self.ui_q = ui_q
        self.on_text = on_text

    def run(self) -> None:
        try:
            while True:
                block = self.audio_q.get()
                if block is None:
                    break
                frames = len(block) // self.channels
                self.engine.feed(self.decoder, block, frames, self.rate,
                                 self.channels, False, self.on_text)
            # Flush the resampler and decode the remaining audio.
            self.engine.feed(self.decoder, None, 0, self.rate,
                             self.channels, True, self.on_text)
        except Exception as exc:  # reported on the Tk thread
            self.ui_q.put(("error", f"decoder: {exc}"))
        finally:
            self.engine.reset(self.decoder)
            self.ui_q.put(("stopped", ""))


# ---------------------------------------------------------------------------
# Tk application
# ---------------------------------------------------------------------------

class App:
    def __init__(self, root: tk.Tk, args: argparse.Namespace, pa: PortAudio,
                 engine: DeepCW, decoder: int) -> None:
        self.root = root
        self.args = args
        self.pa = pa
        self.engine = engine
        self.decoder = decoder

        self.state = "idle"           # idle | running | stopping
        self.closing = False
        self.had_error = False
        self.destroyed = False
        self.capture: CaptureThread | None = None
        self.decode_thread: DecodeThread | None = None
        self.spectrum_thread: SpectrumThread | None = None
        self.stop_event = threading.Event()
        self.audio_q: queue.Queue = queue.Queue(maxsize=100)
        self.spec_q: queue.Queue = queue.Queue(maxsize=4)
        self.ui_q: queue.Queue = queue.Queue()
        self.on_text = TEXT_CALLBACK(self._handle_text)
        self.last_text_time: float | None = None

        self.spec_cols: deque[str] = deque()
        self.spec_counter = 0
        self.spec_size = (0, 0)
        self.spec_geom = (0, 0, 0, 0)
        self.spec_max_cols = 0
        self.spec_col_w = SPECTRUM_COL_W

        self._build_ui()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.after(50, self._poll)

    # -- UI ----------------------------------------------------------------

    def _build_ui(self) -> None:
        self.root.title("DeepCW live decoder")
        self.root.geometry("820x640")
        self.root.minsize(560, 480)

        outer = ttk.Frame(self.root, padding=8)
        outer.grid(row=0, column=0, sticky="nsew")
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(4, weight=1)

        header = ttk.Frame(outer)
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="DeepCW live Morse decoder",
                  font=("TkDefaultFont", 13, "bold")).pack(side="left")
        ttk.Label(header,
                  text=f"{self.pa.version()} · {Path(self.args.model).name}",
                  foreground="#666").pack(side="right")

        controls = ttk.Frame(outer)
        controls.grid(row=1, column=0, sticky="ew", pady=(8, 4))
        self.start_btn = ttk.Button(controls, text="Start", command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(controls, text="Stop", command=self.stop,
                                   state="disabled")
        self.stop_btn.pack(side="left", padx=(6, 0))
        ttk.Button(controls, text="Clear", command=self._clear).pack(
            side="left", padx=(6, 0))
        self.info_var = tk.StringVar(value="Idle")
        ttk.Label(controls, textvariable=self.info_var).pack(side="right")

        meter = ttk.Frame(outer)
        meter.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(meter, text="Input").pack(side="left")
        self.level_var = tk.DoubleVar(value=0.0)
        ttk.Progressbar(meter, variable=self.level_var, maximum=100.0,
                        length=160).pack(side="left", padx=(6, 0))

        self.spectrum = tk.Canvas(outer, height=160, background="#08080c",
                                  highlightthickness=0, bd=0)
        self.spectrum.grid(row=3, column=0, sticky="ew", pady=(0, 6))
        self.spectrum.bind("<Configure>", self._layout_spectrum)

        text_frame = ttk.Frame(outer)
        text_frame.grid(row=4, column=0, sticky="nsew")
        text_frame.rowconfigure(0, weight=1)
        text_frame.columnconfigure(0, weight=1)
        self.text = tk.Text(text_frame, wrap="word", height=12,
                            font="TkFixedFont", state="disabled")
        self.text.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(text_frame, orient="vertical",
                               command=self.text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.text.configure(yscrollcommand=scroll.set)

        self.status_var = tk.StringVar(value="Idle — press Start to listen")
        ttk.Label(outer, textvariable=self.status_var, anchor="w",
                  relief="sunken", padding=(4, 2)).grid(
                      row=5, column=0, sticky="ew", pady=(6, 0))

    def _append(self, text: str) -> None:
        self.text.configure(state="normal")
        self.text.insert("end", text)
        self.text.see("end")
        self.text.configure(state="disabled")

    def _clear(self) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")
        self.last_text_time = None

    # -- Waterfall ---------------------------------------------------------

    def _layout_spectrum(self, _event=None) -> None:
        """Draw the axes and tone band, and reset the waterfall geometry."""
        width = self.spectrum.winfo_width()
        height = self.spectrum.winfo_height()
        if width < 80 or height < 80:
            return
        if (width, height) == self.spec_size:
            return
        self.spec_size = (width, height)

        self.spectrum.delete("all")
        self.spec_cols.clear()

        left, right, top, bottom = 44, 8, 18, 14
        plot_w = width - left - right
        plot_h = height - top - bottom
        self.spec_geom = (left, top, plot_w, plot_h)
        self.spec_col_w = max(SPECTRUM_COL_W,
                              plot_w // SPECTRUM_MAX_COLS)
        self.spec_max_cols = max(1, plot_w // self.spec_col_w)

        def y_of(freq: float) -> float:
            return top + plot_h * (1.0 - freq / SPECTRUM_FMAX)

        tone = self.args.tone_hz
        self.spectrum.create_text(
            width - 8, 3,
            text=f"0–{SPECTRUM_FMAX:.0f} Hz · tone {tone:.0f} "
                 f"±{TONE_HALF_WIDTH:.0f} Hz · last "
                 f"{self.spec_max_cols * SPECTRUM_INTERVAL:.0f} s",
            anchor="ne", fill="#8a8f98", font=("TkDefaultFont", 8))

        for freq in (0, 400, 800, 1200, 1600):
            y = y_of(freq)
            self.spectrum.create_line(left, y, left + plot_w, y,
                                      fill="#262630")
            self.spectrum.create_text(left - 6, y, text=str(freq),
                                      anchor="e", fill="#8a8f98",
                                      font=("TkDefaultFont", 8))

        if 0.0 <= tone <= SPECTRUM_FMAX:
            low = max(0.0, tone - TONE_HALF_WIDTH)
            high = min(SPECTRUM_FMAX, tone + TONE_HALF_WIDTH)
            for freq in (low, high):
                self.spectrum.create_line(
                    left, y_of(freq), left + plot_w, y_of(freq),
                    fill="#ffd23f", tags=("spectrum_marker",))

        self.spectrum.create_rectangle(
            left, top, left + plot_w, top + plot_h,
            outline="#3a3a44", tags=("spectrum_marker",))

    def _clear_spectrum(self) -> None:
        self.spectrum.delete("spectrum")
        self.spec_cols.clear()

    def _append_spectrum(self, levels: list[float]) -> None:
        """Add one time column; the newest column stays at the right edge."""
        left, top, plot_w, plot_h = self.spec_geom
        if plot_w <= 0 or not levels or self.spec_max_cols <= 0:
            return

        if len(self.spec_cols) >= self.spec_max_cols:
            self.spectrum.delete(self.spec_cols.popleft())
        self.spectrum.move("spectrum", -self.spec_col_w, 0)

        self.spec_counter += 1
        tag = f"spectrum_col_{self.spec_counter}"
        x1 = left + plot_w - self.spec_col_w
        x2 = left + plot_w
        row_h = plot_h / len(levels)
        for i, db in enumerate(levels):
            y2 = top + plot_h - i * row_h
            y1 = y2 - row_h
            self.spectrum.create_rectangle(
                x1, y1, x2, y2 + 0.6, fill=level_color(db), width=0,
                tags=("spectrum", tag))
        self.spec_cols.append(tag)
        self.spectrum.tag_raise("spectrum_marker")

    def _handle_text(self, text, _user) -> None:
        # Called from the decode thread; hand the text to the Tk thread.
        if not text:
            return
        decoded = text.decode("utf-8", "replace")
        now = time.monotonic()
        if (self.last_text_time is not None
                and now - self.last_text_time >= TEXT_GAP_SECONDS):
            # Long silence: start a fresh line instead of running the
            # unrelated messages together.
            decoded = "\n" + decoded.lstrip(" ")
        self.last_text_time = now
        self.ui_q.put(("text", decoded))

    # -- Stream lifecycle --------------------------------------------------

    def _pick_device(self) -> Device:
        index = self.args.device
        if index < 0:
            index = self.pa.default_input_device()
        if index < 0:
            raise RuntimeError("no default audio input device; try --list-devices")
        device = self.pa.device(index)
        if device is None:
            raise RuntimeError(f"audio device index {index} does not exist")
        if device.max_input_channels < 1:
            raise RuntimeError(f"{device.name!r} has no input channels")
        return device

    def _open_stream(self, device: Device) -> AudioStream:
        rate = self.args.rate or int(device.default_sample_rate) or 48000
        channels = self.args.channels or 1
        if channels > device.max_input_channels:
            raise RuntimeError(
                f"{device.name!r} supports at most "
                f"{device.max_input_channels} input channel(s)"
            )
        frames = max(64, rate // 50)  # ~20 ms blocks

        candidates = [channels]
        if self.args.channels == 0 and device.max_input_channels >= 2:
            candidates.append(2)      # some devices reject mono capture

        last_error: Exception | None = None
        for count in candidates:
            try:
                return AudioStream(self.pa, device, count, rate, frames)
            except Exception as exc:
                last_error = exc
        assert last_error is not None
        raise last_error

    def start(self) -> None:
        if self.state != "idle":
            return
        try:
            device = self._pick_device()
            stream = self._open_stream(device)
        except Exception as exc:
            self.status_var.set(f"Error: {exc}")
            messagebox.showerror("Cannot start", str(exc), parent=self.root)
            return

        self._clear()
        self._clear_spectrum()
        self.had_error = False
        self.audio_q = queue.Queue(maxsize=100)
        self.spec_q = queue.Queue(maxsize=4)
        self.stop_event = threading.Event()
        self.state = "running"
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.info_var.set(
            f"{device.name} · {device.host_api or 'unknown host API'} · "
            f"{stream.rate} Hz · {stream.channels} ch"
        )
        self.status_var.set("Listening — press Stop to finish the stream")

        self.decode_thread = DecodeThread(
            self.engine, self.decoder, stream.rate, stream.channels,
            self.audio_q, self.ui_q, self.on_text)
        self.spectrum_thread = SpectrumThread(
            stream.rate, stream.channels, self.spec_q, self.ui_q)
        self.capture = CaptureThread(
            stream, self.audio_q, self.spec_q, self.ui_q, self.stop_event)
        self.decode_thread.start()
        self.spectrum_thread.start()
        self.capture.start()

    def stop(self) -> None:
        if self.state != "running":
            return
        self.state = "stopping"
        self.stop_event.set()
        self.stop_btn.configure(state="disabled")
        self.status_var.set("Finishing stream (decoding the tail)…")

    def _report_error(self, message: str) -> None:
        self.had_error = True
        if self.state == "running":
            self.stop()
        self.status_var.set(f"Error: {message}")
        if not self.closing:
            messagebox.showerror("DeepCW", message, parent=self.root)

    def _on_stopped(self) -> None:
        if self.capture is not None:
            self.capture.join(timeout=1.0)
        if self.spectrum_thread is not None:
            self.spectrum_thread.join(timeout=1.0)
        self.capture = None
        self.spectrum_thread = None
        self.decode_thread = None
        self.state = "idle"
        self.level_var.set(0.0)
        self.stop_btn.configure(state="disabled")
        self.start_btn.configure(state="normal")
        if self.closing:
            self.cleanup()
        elif not self.had_error:
            self.status_var.set("Stopped")

    def _poll(self) -> None:
        while True:
            try:
                kind, payload = self.ui_q.get_nowait()
            except queue.Empty:
                break
            if kind == "text":
                self._append(payload)
            elif kind == "spectrum":
                self._append_spectrum(payload)
            elif kind == "spectrum_error":
                print(f"spectrum display: {payload}", file=sys.stderr)
            elif kind == "error":
                self._report_error(payload)
            elif kind == "stopped":
                self._on_stopped()

        if self.capture is not None and self.state == "running":
            self.level_var.set(self.capture.level * 100.0)
        else:
            self.level_var.set(0.0)

        if not self.destroyed:
            self.root.after(50, self._poll)

    # -- Shutdown ----------------------------------------------------------

    def _on_close(self) -> None:
        if self.closing:
            return
        self.closing = True
        if self.state == "idle":
            self.cleanup()
        else:
            self.status_var.set("Finishing stream, then closing…")
            self.stop()

    def cleanup(self) -> None:
        """Idempotent shutdown: stop audio, wait for the worker, free the model."""
        if self.destroyed:
            return
        self.destroyed = True

        self.stop_event.set()
        if self.capture is not None:
            self.capture.join(timeout=2.0)
            self.capture = None
        if self.spectrum_thread is not None:
            self.spectrum_thread.join(timeout=2.0)
            self.spectrum_thread = None
        if self.decode_thread is not None:
            self.decode_thread.join(timeout=10.0)
            self.decode_thread = None

        if self.decoder is not None:
            self.engine.destroy(self.decoder)
            self.decoder = None
        self.pa.terminate()
        try:
            self.root.destroy()
        except tk.TclError:
            pass


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def print_devices(pa: PortAudio) -> None:
    default = pa.default_input_device()
    print(f"PortAudio {pa.version()}")
    print("Input devices:")
    found = False
    for dev in pa.devices():
        if dev.max_input_channels < 1:
            continue
        found = True
        marker = "*" if dev.index == default else " "
        print(
            f" {marker} {dev.index:2d}  {dev.name}  [{dev.host_api}]  "
            f"{dev.max_input_channels} ch, {dev.default_sample_rate:.0f} Hz"
        )
    if not found:
        print("  (none)")
    print("\n* = PortAudio's default input device")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live DeepCW Morse decoder with PortAudio and Tkinter.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", type=Path, default=REPO / "model.onnx")
    parser.add_argument("--metadata", type=Path, default=REPO / "model.onnx.json")
    parser.add_argument("--lib", type=Path, default=HERE / "build" / "libdeepcw.so",
                        help="shared library built by `make -C example`")
    parser.add_argument("--device", type=int, default=-1,
                        help="PortAudio input device index (-1 = default)")
    parser.add_argument("--rate", type=int, default=0,
                        help="capture rate in Hz (0 = device default)")
    parser.add_argument("--channels", type=int, default=0,
                        help="capture channels (0 = mono, falling back to stereo)")
    parser.add_argument("--tone-hz", type=float, default=800.0, metavar="HZ",
                        help="expected CW tone; highlighted +/-50 Hz on the spectrum")
    parser.add_argument("--list-devices", action="store_true",
                        help="list PortAudio input devices and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        pa = PortAudio()
        pa.initialize()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.list_devices:
        try:
            print_devices(pa)
        finally:
            pa.terminate()
        return 0

    if not args.model.is_file():
        print(f"error: model not found: {args.model}", file=sys.stderr)
        pa.terminate()
        return 1
    if not args.metadata.is_file():
        print(f"error: metadata not found: {args.metadata}", file=sys.stderr)
        pa.terminate()
        return 1

    try:
        engine = DeepCW(args.lib)
    except OSError as exc:
        print(f"error: cannot load {args.lib}: {exc}\n"
              f"Build it first with: make -C {HERE}", file=sys.stderr)
        pa.terminate()
        return 1

    try:
        decoder = engine.create(args.model, args.metadata)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        pa.terminate()
        return 1

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"error: cannot open a Tk window: {exc}", file=sys.stderr)
        engine.destroy(decoder)
        pa.terminate()
        return 1

    app = App(root, args, pa, engine, decoder)
    try:
        root.mainloop()
    finally:
        app.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
