# Live decoder example (Python + Tk)

A small live Morse decoder for the C engine. Audio comes from a PortAudio input
device (PulseAudio, PipeWire, JACK, or ALSA), is fed to `deepcw_feed()`, and the
decoded text appears in a Tk window as it is committed. Above the transcript, a
live waterfall shows 0–1600 Hz with the expected CW tone highlighted.

Everything is done with `ctypes` from the Python standard library, so there are no
Python packages to install. Only Tkinter and PortAudio need to be present.

## Requirements

- Python 3.9+ with Tkinter (`python3-tk` on Debian/Ubuntu)
- The PortAudio runtime library (`libportaudio2` on Debian/Ubuntu, `portaudio` on
  Fedora)
- A C compiler and GNU make, to build the shared library

## Build the shared library

```bash
make -C example
```

This compiles `src/*.c` except `main.c` into `example/build/libdeepcw.so`. It
recompiles with `-fPIC` because the repository's `build/libdeepcw.a` is a static
archive and its objects were not built position-independent, so `ctypes` cannot
load them directly.

## List input devices

```bash
python3 example/deepcw_tk.py --list-devices
```

The index on the left is what `--device` expects. PortAudio's default input device
is marked with `*`. ALSA prints a pile of probing warnings to stderr while
enumerating devices on many systems; they are harmless.

## Run

```bash
# Default input device, full model
python3 example/deepcw_tk.py

# A specific device
python3 example/deepcw_tk.py --device 12

# The small narrow-band model (expects a tone near 800 Hz)
python3 example/deepcw_tk.py \
    --model model_narrow.onnx \
    --metadata model_narrow.onnx.json
```

Press **Start** to listen and **Stop** to finish the stream. The decoder can only
commit text once about two seconds of audio have accumulated, so the first
characters appear after a short delay. Stopping flushes the resampler and decodes
the remaining tail, which can take a moment for the last window.

## Options

| Option | Meaning |
| --- | --- |
| `--model FILE` | ONNX model (default `model.onnx`) |
| `--metadata FILE` | Metadata JSON (default `model.onnx.json`) |
| `--lib FILE` | Shared library (default `example/build/libdeepcw.so`) |
| `--device N` | PortAudio input index, `-1` for the default |
| `--rate HZ` | Capture rate, `0` for the device's default |
| `--channels N` | Capture channels, `0` means mono with a stereo fallback |
| `--tone-hz HZ` | Expected CW tone, highlighted ±50 Hz (default `800`) |
| `--list-devices` | Print input devices and exit |

## Reading the waterfall

The waterfall is a scrolling spectrum: frequency runs bottom (0 Hz) to top
(1600 Hz), time runs left (oldest) to right (newest), and each column is 100 ms.
A CW signal appears as a bright horizontal dash; the gaps between dits and dahs
are visible along the time axis. Two yellow lines mark the expected tone ±50 Hz,
so a correctly tuned signal sits between them.

The default marker is 800 Hz, which is the centre of both models' input bands:
the full model uses 400–1200 Hz and the narrow model 787.5–812.5 Hz. If you are
using the full model with a 700 Hz tone, pass `--tone-hz 700` so the marker
follows the signal you are actually listening for.

## How it works

- PortAudio is opened in **blocking read mode**: `Pa_OpenStream` is given a NULL
  callback and `Pa_ReadStream` is called from a background thread. This avoids a
  C callback invoked from PortAudio's own thread, which is the fiddly part of a
  `ctypes` binding.
- The capture thread reads ~20 ms float32 blocks at the device's default rate and
  queues them. The queue holds at most about two seconds; if decoding ever falls
  behind, the oldest block is dropped rather than letting latency grow.
- A decoder thread calls `deepcw_feed(decoder, samples, frames, rate, channels, 0, ...)`.
  The C side downmixes and resamples, so the capture rate and channel count do not
  need to match the model's 3200 Hz.
- The `deepcw_text_fn` callback runs on the decoder thread. It only pushes text
  into a `queue.Queue`; the Tk thread drains it every 50 ms and appends to the
  text widget. No Tk calls happen off the main thread. If text arrives after 10
  seconds or more with no decoded text, the callback prefixes it with a newline
  so separate messages are easy to tell apart.
- The waterfall is computed in its own thread from the same 20 ms blocks. The
  analyser box-averages the audio down to ~5.5 kHz and runs a Goertzel filter at
  65 frequencies, so it needs no numpy and costs well under a millisecond per
  column. One 65-row column is added to a scrolling canvas every 100 ms.
- **Stop** sets a flag, closes the stream once the current read returns, and sends
  a sentinel to the decoder thread. That thread calls `deepcw_feed(..., final=1)`
  to flush the tail and then `deepcw_decoder_reset()` so the next **Start** reuses
  the loaded model. The spectrum thread stops on the same kind of sentinel.
- Closing the window while listening waits for the decoder to finish before
  destroying the model and terminating PortAudio, so the UI stays responsive.

## Troubleshooting

- `ModuleNotFoundError: No module named 'tkinter'` — install `python3-tk`.
- `PortAudio not found` — install the runtime library listed above.
- `cannot open '...' at ... Hz, 1 ch` — run `--list-devices` and pick an input
  explicitly with `--device`, or try `--channels 2`.
- If `--list-devices` is very noisy, that is PortAudio probing ALSA PCM names;
  the device list itself is still correct.
- The example only listens. It never transmits.
