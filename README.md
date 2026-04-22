# Voice AI Agent - Speech to Text (Step 1)

## Modules & Dependencies
- **openai-whisper**: Core for local/offline speech-to-text transcription using 'tiny' model (free, no API key).
- **pyaudio**: Records audio from microphone.
- **torch/torchaudio**: Backend for Whisper model inference (PyTorch).
- **soundfile**: Handles audio file I/O.
- **FFmpeg** (system): Required by Whisper for audio decoding/processing various formats (must install separately).

## Setup
1. Activate venv: `venv\Scripts\activate`
2. Install deps: `pip install -r requirements.txt`
3. Install FFmpeg: `winget install ffmpeg` or download from https://ffmpeg.org/download.html (add to PATH).
4. Run: `python speech_to_text.py`

## Usage
- Run script.
- Speak into mic for 5s.
- Get transcribed text printed.

Local, free Whisper model downloaded on first run (~75MB).

