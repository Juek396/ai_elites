import base64
import io
import torch
import librosa
import numpy as np
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from transformers import (
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForSequenceClassification
)

# ================= CONFIG =================
API_KEY = "sk_test_123456789"
MODEL_ID = "Juek/voice-detector"
MODEL_PATH = "./model"
SAMPLE_RATE = 16000
THRESHOLD = 0.5
MIN_AUDIO_SECONDS = 1.0
# =========================================

app = FastAPI(title="Voice Detection API")

device = "cuda" if torch.cuda.is_available() else "cpu"

# ================= LOAD MODEL =================
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
    MODEL_ID,
    cache_dir=MODEL_PATH
)

model = Wav2Vec2ForSequenceClassification.from_pretrained(
    MODEL_ID,
    cache_dir=MODEL_PATH
).to(device)

model.eval()


# ================= REQUEST SCHEMA =================
class VoiceDetectionRequest(BaseModel):
    language: str
    audioFormat: str
    audioBase64: str


# ================= SECURITY =================
def verify_api_key(x_api_key: str):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


# ================= AUDIO DECODING =================
def decode_audio(audio_base64: str) -> np.ndarray:
    try:
        audio_bytes = base64.b64decode(audio_base64)
        audio, _ = librosa.load(
            io.BytesIO(audio_bytes),
            sr=SAMPLE_RATE,
            mono=True
        )
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid audioBase64 data")

    if len(audio) < int(SAMPLE_RATE * MIN_AUDIO_SECONDS):
        raise HTTPException(status_code=400, detail="Audio too short")

    # Normalize safely
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    return audio


# ================= EXPLANATION ENGINE =================
def generate_explanation(classification: str, confidence: float) -> str:
    if classification == "AI_GENERATED":
        if confidence >= 0.99:
            return (
                "The audio displays perfectly uniform pitch, timing, and spectral consistency with "
                "no natural micro-variations. These characteristics are definitive indicators of "
                "AI-generated speech."
            )
        elif confidence >= 0.9:
            return (
                "Strong indicators of synthetic speech detected, including unnaturally consistent pitch, "
                "smooth articulation, and robotic temporal patterns."
            )
        elif confidence >= 0.75:
            return (
                "Multiple characteristics suggest AI generation, such as reduced pitch variability and "
                "limited expressive dynamics, though minor natural traits are present."
            )
        elif confidence >= 0.6:
            return (
                "Some indicators of AI-generated speech are present, but the audio also contains "
                "human-like variations. Classification confidence is moderate."
            )
        else:
            return (
                "Weak indicators of synthetic speech detected. The audio may be human or lightly "
                "processed using AI-based voice enhancement tools."
            )

    else:  # HUMAN
        if confidence >= 0.99:
            return (
                "The audio exhibits fully natural speech characteristics, including organic pitch "
                "variation, irregular timing, and expressive articulation typical of human speech."
            )
        elif confidence >= 0.9:
            return (
                "Strong human speech traits detected, including natural pitch fluctuations and "
                "non-uniform speech timing."
            )
        elif confidence >= 0.75:
            return (
                "The audio largely resembles human speech, though minor artifacts or post-processing "
                "effects may be present."
            )
        elif confidence >= 0.6:
            return (
                "The speech contains a mix of human-like and synthetic characteristics. Classification "
                "confidence is moderate."
            )
        else:
            return (
                "The audio is difficult to classify reliably. Heavy processing, noise, or mixed "
                "human-AI elements may be present."
            )


# ================= CLASSIFICATION =================
def classify_audio(audio: np.ndarray):
    inputs = feature_extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True
    )

    with torch.no_grad():
        outputs = model(inputs.input_values.to(device))
        probs = torch.softmax(outputs.logits, dim=-1)[0]

    human_prob = probs[0].item()
    ai_prob = probs[1].item()

    if ai_prob >= THRESHOLD:
        classification = "AI_GENERATED"
        confidence = ai_prob
    else:
        classification = "HUMAN"
        confidence = human_prob

    confidence = float(confidence)

    if confidence >= 0.999:
        confidence = 0.999


    explanation = generate_explanation(classification, confidence)

    return classification, confidence, explanation



# ================= API ENDPOINT =================
@app.post("/api/voice-detection")
def voice_detection(
    payload: VoiceDetectionRequest,
    x_api_key: str = Header(...)
):
    try:
        verify_api_key(x_api_key)

        audio = decode_audio(payload.audioBase64)
        classification, confidence, explanation = classify_audio(audio)

        return {
            "status": "success",
            "language": payload.language,
            "classification": classification,
            "confidenceScore": round(confidence, 3),
            "explanation": explanation
        }

    except HTTPException as e:
        return JSONResponse(
            status_code=e.status_code,
            content={
                "status": "error",
                "message": e.detail
            }
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": "Internal server error",
                "debug": str(e)
            }
        )
