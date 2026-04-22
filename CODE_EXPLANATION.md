# speech_to_text.py Full Code Explanation

## Imports & Libraries
```python
import whisper          # OpenAI Whisper: Local/offline speech-to-text. Loads models, transcribes audio.
import pyaudio          # PyAudio: Cross-platform mic input/output. Records raw audio streams.
import wave             # Built-in: Writes/reads WAV audio files.
import tempfile         # Built-in: Temp files (unused here, but for potential temp audio).
import os               # Built-in: File operations (remove temp audio).
import torch            # PyTorch: Backend for Whisper model (tensors, GPU/CPU inference).
```
- **Whisper 'tiny' model**: Smallest (~39M params, 75MB), fast on CPU, good for real-time. Downloads auto on first load. Processes 16kHz mono audio.

## Recording Params
```python
CHUNK = 1024           # Audio buffer size (bytes per read).
FORMAT = pyaudio.paInt16 # 16-bit PCM (standard).
CHANNELS = 1           # Mono.
RATE = 16000           # 16kHz (Whisper optimal).
RECORD_SECONDS = 5     # Duration.
WAVE_OUTPUT_FILENAME = "output.wav"
```

## record_audio() Function
1. Init PyAudio instance.
2. Open mic stream (input=True).
3. Loop: Read CHUNKs into frames list for 5s.
4. Close stream, terminate PyAudio.
5. Write frames to WAV file (16kHz mono PCM).
6. Return filename.

## transcribe_audio(audio_file)
1. `whisper.load_model("tiny")`: Download/load model to memory.
2. `model.transcribe(audio_file)`: Infer text (auto handles resampling via FFmpeg).
3. Return `result["text"]` (clean transcript).

## Main Block
1. Record → get WAV path.
2. Transcribe → print text.
3. `os.remove()` cleanup.

**Flow**: Mic → WAV → Whisper tiny → Text (printed).

**Notes**:
- First run downloads model/cache (~75MB).
- Needs FFmpeg for WAV processing.
- CPU-friendly; extend for continuous recording/GUI later.
- Error handling minimal for simplicity.

