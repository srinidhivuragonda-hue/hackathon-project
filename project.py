import streamlit as st
import requests
import base64

BACKEND_URL = "http://127.0.0.1:8000/process"

st.set_page_config(page_title="EchoVerse - LLM to Audio", layout="centered")

st.title("🎧 EchoVerse — LLM → Emotion TTS")
st.caption("Granite (Hugging Face) for optional summary • Edge TTS for emotions")

text_input = st.text_area("Enter text (or paste a document):", height=220)

col1, col2 = st.columns(2)
with col1:
    use_granite = st.checkbox("Summarize with Granite", value=False)
with col2:
    emotion = st.selectbox("Emotion", ["neutral", "sad", "angry", "excited"], index=0)

if st.button("Generate Audio"):
    if not text_input.strip():
        st.error("Please enter some text.")
    else:
        with st.spinner("Processing..."):
            try:
                resp = requests.post(BACKEND_URL, json={
                    "text": text_input,
                    "use_granite_summary": use_granite,
                    "emotion": emotion
                })
                data = resp.json()
                if "error" in data:
                    st.error(data["error"])
                else:
                    final_text = data["final_text"]
                    audio_b64 = data["audio_base64"]
                    audio_bytes = base64.b64decode(audio_b64)

                    st.subheader("📖 Output Text")
                    st.write(final_text)

                    st.subheader("🔊 Audio Preview")
                    st.audio(audio_bytes, format="audio/mp3")
                    st.download_button("⬇ Download MP3", audio_bytes, file_name=f"echoverse_{emotion}.mp3")
            except Exception as e:
                st.error(f"Request failed: {e}")