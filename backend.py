import os
import base64
import tempfile
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import edge_tts  # Microsoft Edge TTS (no API key required)

# ---------- Config ----------
HF_TOKEN = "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"  # <-- put your HuggingFace token here
MODEL_NAME = "ibm-granite/granite-3.3-2b-instruct"

# Lazy globals
_tokenizer = None
_model = None

def get_granite():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            token=HF_TOKEN,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )
        _model.eval()
    return _tokenizer, _model

# Map UI emotions → Edge-tts "style"
STYLE_MAP = {
    "neutral": None,
    "sad": "sad",
    "angry": "angry",
    "excited": "cheerful",  # Edge-TTS supports "cheerful"
}

EDGE_VOICE = "en-US-AriaNeural"

# ---------- FastAPI ----------
app = FastAPI(title="EchoVerse Backend (Granite + Edge TTS)")

class ProcessRequest(BaseModel):
    text: str
    use_granite_summary: bool = False
    emotion: Literal["neutral", "sad", "angry", "excited"] = "neutral"

def summarize_with_granite(text: str) -> str:
    tokenizer, model = get_granite()

    conversation = [
        {"role": "system", "content": f"Document: {text[:2000]}"},
        {"role": "user", "content": "Summarize the main points of the document in 5-7 concise bullet points."}
    ]

    inputs = tokenizer.apply_chat_template(
        conversation,
        return_tensors="pt",
        add_generation_prompt=True
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            eos_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    return response.strip()

async def synthesize_edge_tts(text: str, emotion: str) -> bytes:
    style_map = {
        "sad": "sad",
        "angry": "angry",
        "excited": "excited"
    }

    style = style_map.get(emotion, None)

    if style:
        ssml_text = f"""
        <speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis"
               xmlns:mstts="https://www.w3.org/2001/mstts"
               xml:lang="en-US">
            <voice name="en-US-JennyNeural">
                <mstts:express-as style="{style}">
                    {text}
                </mstts:express-as>
            </voice>
        </speak>
        """
        communicate = edge_tts.Communicate(ssml_text)
    else:
        # Neutral → plain text with voice
        communicate = edge_tts.Communicate(text, voice=EDGE_VOICE)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        out_path = tmp.name

    await communicate.save(out_path)

    with open(out_path, "rb") as f:
        audio_bytes = f.read()

    try:
        os.remove(out_path)
    except OSError:
        pass

    return audio_bytes


@app.post("/process")
async def process(req: ProcessRequest):
    try:
        final_text = req.text
        if req.use_granite_summary:
            final_text = summarize_with_granite(req.text)

        audio_bytes = await synthesize_edge_tts(final_text, req.emotion)
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

        return {
            "final_text": final_text,
            "audio_base64": audio_b64
        }
    except Exception as e:
        return {"error": str(e)}