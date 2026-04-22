import streamlit as st
import os
from speech_to_text import record_audio, record_audio_vad, transcribe_audio, check_and_setup_ffmpeg
from llm_processor import process_with_llm
from config import VAD_AGGRESSIVENESS, VAD_SILENCE_TIMEOUT, VAD_MAX_DURATION

st.set_page_config(page_title="Voice AI Agent", page_icon="🎙️")
st.title("🎙️ Voice AI Agent")
st.caption("Speak commands like: 'Clock me in' or 'Show my attendance'")

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("System Status")
    if check_and_setup_ffmpeg():
        st.success("FFmpeg ready ✅")
    else:
        st.error("FFmpeg missing ❌")
        st.code("winget install ffmpeg", language="bash")

    st.divider()
    st.header("Recording Settings")

    mode = st.radio("Mode", ["🤖 Auto (VAD)", "⏱️ Manual"])

    if mode == "⏱️ Manual":
        manual_seconds = st.slider("Duration (seconds)", 3, 20, 6)
    else:
        # VAD parameters are configured in config.py
        # vad_level = st.slider("Aggressiveness (0–3)", 0, 3, 2,
        #                       help="Higher = filters more background noise")
        # silence_sec = st.slider("Silence timeout (s)", 0.5, 3.0, 1.5, step=0.5,
        #                         help="Stops recording after this much silence")
        # max_sec = st.slider("Max duration (s)", 5, 30, 20,
        #                     help="Hard stop even if still speaking")
        st.caption("VAD settings are managed in `config.py`")

    st.divider()
    st.info("Ollama must be running:\n`ollama serve`\n\nPull model:\n`ollama pull llama3`")


# ── SHARED: transcribe + intent display ─────────────────────────────────────
def process_and_display(audio_path):
    st.audio(audio_path)

    with st.spinner("Transcribing..."):
        text = transcribe_audio(audio_path)

    st.markdown("#### 📝 Transcription")
    st.info(text)

    if text and not text.startswith("ERROR") and text != "No speech detected.":
        with st.spinner("Analyzing intent..."):
            intent, entities = process_with_llm(text)
        st.markdown("#### 🤖 AI Understanding")
        col1, col2 = st.columns(2)
        # col1.metric("Intent", intent)
        col1.caption(f"Intent: {intent}")
        col2.json(entities)
    
    if os.path.exists(audio_path):
        os.remove(audio_path)


# ── TABS ─────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🎤 Live Recording", "📁 Upload Audio"])

with tab1:
    st.subheader("Live Voice Input")

    if mode == "🤖 Auto (VAD)":
        st.info("Starts recording when you speak, stops automatically on silence.")
        if st.button("🔴 Start Listening", type="primary"):
            with st.spinner("Listening... speak your command."):
                audio_path = record_audio_vad(
                    vad_aggressiveness=VAD_AGGRESSIVENESS,
                    silence_timeout=VAD_SILENCE_TIMEOUT,
                    max_duration=VAD_MAX_DURATION,
                )
            if not audio_path:
                st.warning("No speech detected. Try speaking louder or reduce aggressiveness.")
            else:
                st.success("Got it!")
                process_and_display(audio_path)
    else:
        st.info(f"Records for {manual_seconds} seconds after you click.")
        if st.button("🔴 Start Recording", type="primary"):
            with st.spinner(f"Recording for {manual_seconds}s... Speak now!"):
                audio_path = record_audio(seconds=manual_seconds)
            if not audio_path:
                st.error("Recording failed. Check your microphone.")
            else:
                st.success("Done!")
                process_and_display(audio_path)

with tab2:
    st.subheader("Upload Audio File")
    uploaded = st.file_uploader("Choose an audio file", type=["wav", "mp3", "m4a", "ogg"])

    if uploaded:
        temp_path = f"temp_{uploaded.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded.getbuffer())
        st.audio(uploaded)

        if st.button("▶️ Transcribe & Analyze"):
            process_and_display(temp_path)
        elif os.path.exists(temp_path):
            os.remove(temp_path)
