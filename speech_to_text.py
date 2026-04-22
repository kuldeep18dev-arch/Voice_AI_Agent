import os
import shutil
import wave
import collections
import numpy as np
import sounddevice as sd
import torch
import whisper
from faster_whisper import WhisperModel
import time

try:
    import webrtcvad
except ImportError:
    import webrtcvad_wheels as webrtcvad  # fallback: pip install webrtcvad-wheels

# --- Config ---
SAMPLE_RATE = 16000
CHANNELS = 1
TEMP_WAV = "temp_voice.wav"
WHISPER_MODEL = "tiny"

FRAME_MS = 30
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)  # 480 samples
FRAME_BYTES = FRAME_SIZE * 2                      # 960 bytes (int16)

_model = None


def get_model():
    global _model
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = WhisperModel(WHISPER_MODEL, device=device)
    return _model


def check_and_setup_ffmpeg():
    return shutil.which("ffmpeg") is not None


def _save_wav(frames: list, output_file: str):
    with wave.open(output_file, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"".join(frames))


# ── AUTO MODE: VAD ──────────────────────────────────────────────────────────
def record_audio_vad(
    output_file=TEMP_WAV,
    vad_aggressiveness=2,
    silence_timeout=1.5,
    max_duration=20,
):
    vad = webrtcvad.Vad(vad_aggressiveness)

    silence_frames_needed = int(silence_timeout * 1000 / FRAME_MS)
    pre_buffer = collections.deque(maxlen=int(300 / FRAME_MS))  # 300ms pre-roll
    ring_buffer = collections.deque(maxlen=silence_frames_needed)

    recorded = []
    speech_started = False
    max_frames = int(max_duration * 1000 / FRAME_MS)
    frame_count = 0

    print("🎤 VAD listening...")

    stream = sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=FRAME_SIZE,
    )

    try:
        stream.start()
        while frame_count < max_frames:
            raw, _ = stream.read(FRAME_SIZE)
            frame = bytes(raw)
            frame_count += 1

            if len(frame) != FRAME_BYTES:
                continue

            is_speech = vad.is_speech(frame, SAMPLE_RATE)

            if not speech_started:
                pre_buffer.append(frame)
                if is_speech:
                    print("   Speech detected, recording...")
                    speech_started = True
                    recorded.extend(list(pre_buffer))
                    ring_buffer.clear()
            else:
                recorded.append(frame)
                ring_buffer.append(is_speech)
                if len(ring_buffer) == ring_buffer.maxlen and not any(ring_buffer):
                    print("   Silence — stopping.")
                    break

        stream.stop()
        stream.close()

    except Exception as e:
        stream.stop()
        stream.close()
        print(f"[ERROR] VAD failed: {e}")
        return None

    if not speech_started or not recorded:
        print("⚠️  No speech detected.")
        return None

    duration = len(recorded) * FRAME_MS / 1000
    print(f"✅ Captured {duration:.1f}s")
    _save_wav(recorded, output_file)
    return output_file


# ── MANUAL MODE: Fixed duration ─────────────────────────────────────────────
def record_audio(seconds=6, output_file=TEMP_WAV):
    try:
        print(f"🎤 Recording {seconds}s...")
        audio = sd.rec(
            int(seconds * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
        )
        sd.wait()

        rms = np.sqrt(np.mean(audio.astype(np.float32) ** 2))
        print(f"   RMS: {rms:.1f}")
        if rms < 10:
            print("⚠️  Very low audio — check mic")

        _save_wav([audio.tobytes()], output_file)
        print(f"✅ Saved {output_file}")
        return output_file

    except Exception as e:
        print(f"[ERROR] {e}")
        return None


# ── TRANSCRIPTION ────────────────────────────────────────────────────────────
def transcribe_audio(file_path):
    if not file_path or not os.path.exists(file_path):
        return "ERROR: Audio file not found."
    if not check_and_setup_ffmpeg():
        return "ERROR: FFmpeg not found. Run: winget install ffmpeg"
    start_time = time.perf_counter()
    try:
        model = get_model()
        # device = next(model.parameters()).device.type
        segments, info = model.transcribe(
            file_path,
            language="en",
            no_speech_threshold=0.4,
            vad_filter=True,
            condition_on_previous_text=True,
            temperature=0.0,
            beam_size=1,
            best_of=1
            # logprob_threshold=-1.0
        )
        # result = model.transcribe(
        #     file_path,
        #     fp16=(device == "cuda"),
        #     language="en",
        #     condition_on_previous_text=False,
        #     no_speech_threshold=0.4,
        #     logprob_threshold=-1.0,
        # )
        # text = result["text"].strip()
        text = " ".join([segment.text for segment in segments]).strip()

        processing_time = time.perf_counter() - start_time
        print(f"⏱️  Transcription took {processing_time:.1f}")
        return text if text else "No speech detected."
    except Exception as e:
        return f"ERROR: {e}"
