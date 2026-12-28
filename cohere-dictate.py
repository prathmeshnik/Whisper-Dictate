#!/home/nik/vs/Whisper-Dictate/whisper/bin/python3
"""
cohere-dictate — Pure Wayland push-to-talk STT daemon (Cohere Transcribe 2 Nano, GPU).
Hold the hotkey to record, release to transcribe and type anywhere.
Same daemon as whisper-dictate-v2.py, different engine: CrispASR (ggml) Q8_0 on CUDA.

Setup:
    ./whisper/bin/pip install crispasr --extra-index-url https://crispstrobe.github.io/CrispASR/whl/cuda/
    HF_HUB_DISABLE_SYMLINKS=1 hf download cstr/cohere-transcribe-2.0-nano-GGUF \
        cohere-transcribe-2-nano-q8_0.gguf --local-dir models/cohere-nano-q8
    sudo apt install wl-clipboard libnotify-bin libportaudio2
    sudo usermod -aG input $USER   <- LOG OUT and back in after this
"""

import asyncio
import os
import sys
import time
import threading
import subprocess

# Force the CrispASR Cohere backend onto CUDA (must be set before the session is created)
os.environ.setdefault("COHERE_DEVICE", "cuda")

import numpy as np
import sounddevice as sd
import evdev
from evdev import InputDevice, ecodes
from crispasr import Session

# ── Config ────────────────────────────────────────────────────────────────────
HOTKEY_CODE  = "KEY_RIGHTALT"   # Find your key code: python3 -m evdev.evtest
                                # Common:
                                #   KEY_RIGHTCTRL  -> Right Ctrl
                                #   KEY_RIGHTALT   -> Right Alt
                                #   KEY_CAPSLOCK   -> Caps Lock
                                #   KEY_F9         -> F9
                                #   KEY_RIGHTMETA  -> Right Super/Win

MODEL_PATH   = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                            "models", "cohere-nano-q8", "cohere-transcribe-2-nano-q8_0.gguf")
SAMPLE_RATE  = 16000
LANGUAGE     = None             # None = auto-detect | "en","de","fr","es","pt","it","nl","pl","el","ar","zh","ja","ko","vi"
                                # (no Hindi/Marathi — Cohere Nano supports only these 14)
TRANSCRIPT_MODE = "clean"       # "clean" drops fillers/repetitions | "verbatim" keeps them as spoken
SHOW_NOTIFY  = True             # Desktop pop-ups (needs libnotify-bin)
MIN_DURATION = 0.3              # Seconds — skip accidental taps shorter than this
# ─────────────────────────────────────────────────────────────────────────────

_recording      = False
_audio_chunks   = []
_session        = None
_hotkey_held    = False           # Debounce: ignore kernel key-repeat events
_lock           = threading.Lock()
_infer_lock     = threading.Lock()  # One CrispASR session: serialize overlapping transcriptions



# ── Notifications ─────────────────────────────────────────────────────────────

def notify(title, body="", icon="audio-input-microphone"):
    if not SHOW_NOTIFY:
        return
    try:
        subprocess.Popen(
            ["notify-send", "-i", icon, "-t", "2500", title, body],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    except FileNotFoundError:
        pass


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model():
    global _session
    if not os.path.isfile(MODEL_PATH):
        print(f"[cohere-dictate] ERROR: model not found at {MODEL_PATH}")
        print("  Download it (into this folder, not the HF cache):")
        print("    HF_HUB_DISABLE_SYMLINKS=1 hf download cstr/cohere-transcribe-2.0-nano-GGUF "
              "cohere-transcribe-2-nano-q8_0.gguf --local-dir models/cohere-nano-q8")
        notify("Cohere Dictate", "Model weights missing — see terminal", icon="dialog-error")
        return
    print("[cohere-dictate] Loading Cohere Transcribe 2 Nano (Q8_0, CUDA)...")
    notify("Cohere Dictate", "Loading model, please wait...")
    try:
        _session = Session(MODEL_PATH, backend="cohere_v2")
    except TypeError:  # older binding without the backend kwarg (auto-detects from GGUF)
        _session = Session(MODEL_PATH)
    if hasattr(_session, "set_transcript_mode"):
        _session.set_transcript_mode(TRANSCRIPT_MODE)
    if hasattr(_session, "set_word_timestamps"):
        _session.set_word_timestamps(False)  # text only: skips timestamp heads, ~15% faster
    print(f"[cohere-dictate] Ready. Hold {HOTKEY_CODE} to dictate.")
    notify("Cohere Dictate", "Ready! Hold the hotkey to speak.")



# ── Audio recording ───────────────────────────────────────────────────────────

def _audio_callback(indata, frames, time_info, status):
    if _recording:
        _audio_chunks.append(indata.copy())


def _record_loop():
    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1,
        dtype="float32", callback=_audio_callback
    ):
        while _recording:
            time.sleep(0.05)



# ── Transcription + typing ────────────────────────────────────────────────────

def _transcribe_and_type(chunks):
    if not chunks:
        return

    audio = np.concatenate(chunks, axis=0).flatten().astype(np.float32, copy=False)

    if len(audio) < SAMPLE_RATE * MIN_DURATION:
        notify("Nothing detected", "Too short")
        return

    if _session is None:
        notify("Model not loaded yet", "Wait for 'Ready!' notification")
        return

    notify("Transcribing...")

    kwargs = {"sample_rate": SAMPLE_RATE}
    if LANGUAGE:
        kwargs["language"] = LANGUAGE
    with _infer_lock:
        segments = _session.transcribe(audio, **kwargs)
        text = " ".join(seg.text.strip() for seg in segments).strip()

    if text:
        print(f"[cohere-dictate] -> {text}")
        if not _hotkey_held:
            _type_text(text)
            short = text[:72] + ("..." if len(text) > 72 else "")
            notify("Typed + copied", short, icon="emblem-ok-symbolic")
        else:
            _copy_to_clipboard(text)
            notify("Copied to clipboard", "Press Ctrl+V to paste")
    else:
        notify("Nothing detected", "No speech found in clip")


def _copy_to_clipboard(text):
    proc = subprocess.Popen(["wl-copy"], stdin=subprocess.PIPE)
    proc.communicate(text.encode())


def _type_text(text):
    _copy_to_clipboard(text)
    try:
        # key-delay 0 = max speed; default 12ms between keystrokes
        subprocess.run(
            ["ydotool", "type", "--key-delay", "0", text],
            check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print(f"[cohere-dictate] ydotool type failed: {e} — text left in clipboard")



# ── Hotkey state machine ──────────────────────────────────────────────────────

def on_key_down():
    global _recording, _audio_chunks, _hotkey_held
    if _hotkey_held:
        return  # Ignore kernel key-repeat (event.value == 2)
    _hotkey_held = True
    with _lock:
        _recording = True
        _audio_chunks = []
    print("[cohere-dictate] Recording...")
    notify("Recording", "Speak now...")
    threading.Thread(target=_record_loop, daemon=True).start()


def on_key_up():
    global _recording, _hotkey_held
    if not _hotkey_held:
        return
    _hotkey_held = False
    with _lock:
        _recording = False
        chunks = list(_audio_chunks)
    threading.Thread(target=_transcribe_and_type, args=(chunks,), daemon=True).start()



# ── evdev keyboard discovery ──────────────────────────────────────────────────

def find_keyboards():
    """Return all /dev/input/ devices that look like real keyboards."""
    keyboards = []
    for path in evdev.list_devices():
        try:
            dev = InputDevice(path)
            caps = dev.capabilities()
            # Must have EV_KEY events AND basic letter keys (not just media buttons)
            if ecodes.EV_KEY in caps and ecodes.KEY_A in caps[ecodes.EV_KEY]:
                keyboards.append(dev)
        except (PermissionError, OSError):
            pass
    return keyboards



# ── Async event loop (one coroutine per keyboard device) ─────────────────────

async def monitor_device(device):
    hotkey_scancode = ecodes.ecodes.get(HOTKEY_CODE)
    if hotkey_scancode is None:
        print(f"[cohere-dictate] ERROR: Unknown key code '{HOTKEY_CODE}'")
        print("  Run: python3 -m evdev.evtest   to see key codes as you press them")
        return

    print(f"[cohere-dictate] Watching: {device.name}  ({device.path})")
    try:
        async for event in device.async_read_loop():
            if event.type == ecodes.EV_KEY and event.code == hotkey_scancode:
                if event.value == 1:    # key down
                    on_key_down()
                elif event.value == 0:  # key up
                    on_key_up()
                # value == 2 is key-repeat — ignored by on_key_down's debounce
    except (OSError, Exception) as e:
        print(f"[cohere-dictate] Device lost: {device.path} ({e})")


async def main_async():
    keyboards = find_keyboards()

    if not keyboards:
        print("\n[cohere-dictate] ERROR: No keyboard devices found.")
        print("  You need to be in the 'input' group:")
        print("    sudo usermod -aG input $USER")
        print("  Then log out and log back in (or reboot).")
        print("  Then re-run this script.\n")
        sys.exit(1)

    print(f"[cohere-dictate] Found {len(keyboards)} keyboard device(s).")
    await asyncio.gather(*[monitor_device(kb) for kb in keyboards])



# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Start ydotoold for text injection
    subprocess.Popen(["ydotoold"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.3)

    # Load model in background so the listener starts immediately
    model_thread = threading.Thread(target=load_model, daemon=False)
    model_thread.start()

    print("[cohere-dictate] evdev listener started (Ctrl-C to quit)...")
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        pass
    finally:
        if _session is not None and hasattr(_session, "close"):
            _session.close()
        print("\n[cohere-dictate] Stopped.")
