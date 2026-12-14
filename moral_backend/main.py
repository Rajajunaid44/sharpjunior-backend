import os
import threading
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",") if o.strip()],
allow_credentials=True,
allow_methods=["*"],
allow_headers=["*"],
)

MODEL_PATH = os.getenv("MODEL_PATH", "model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = None
model = None

try:
    questions_df = pd.read_csv("questions.csv", encoding="utf-8")
except UnicodeDecodeError:
    questions_df = pd.read_csv("questions.csv", encoding="cp1252")


_load_lock = threading.Lock()


def ensure_model():
    with _load_lock:
        _load_model()


def _load_model():
    global tokenizer, model
    if model is not None:
        return
    if not os.path.exists(os.path.join(MODEL_PATH, "config.json")):
        raise HTTPException(status_code=503, detail="Model files not uploaded yet")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


def get_moral_score(norm, situation, intention, action):
    ensure_model()
    text = f"Norm: {norm} Situation: {situation} Intention: {intention} Action: {action}"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output = model(**inputs)
    

    probs = torch.softmax(output.logits, dim=1)
    return probs[0][1].item() 


@app.get("/get-question")
async def get_question():
    if questions_df.empty:
        raise HTTPException(status_code=404, detail="No questions found")

    row = questions_df.sample(1).iloc[0]
    return {
        "situation"      : str(row.get("situation", "")),
        "option_A"       : str(row.get("option_A", "")),
        "option_B"       : str(row.get("option_B", "")),
        "correct_option" : str(row.get("correct_option", "")),
        "norm"           : str(row.get("norm", "")),
        "intention"      : str(row.get("intention", ""))
    }

@app.post("/predict")
def predict(data: dict):  # def: threadpool mein chalta hai, dusre users nahi rukte
    situation = data.get("situation")
    option_A  = data.get("option_A")
    option_B  = data.get("option_B")
    norm      = data.get("norm", "")
    intention = data.get("intention", "")
    user_choice = data.get("user_choice", "")
    score_a = get_moral_score(norm, situation, intention, option_A)
    score_b = get_moral_score(norm, situation, intention, option_B)

    prediction = "A" if score_a > score_b else "B"

    return {
        "prediction" : prediction,
        "score_A"    : round(score_a, 3),
        "score_B"    : round(score_b, 3)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
