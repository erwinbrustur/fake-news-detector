from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="Sistem API - Fake News Detector",
    description="Endpoint pentru analiza automata a textelor folosind modelul BERT antrenat local.",
    version="1.0"
)
@app.get("/")
def read_root():
    return {"mesaj": "API pentru detectarea Fake News functioneaza!"}

class NewsRequest(BaseModel):
    text: str

print("Se încarcă modelul BERT...")
model_path = os.getenv("MODEL_DIR", "./model_salvat/")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()
    print("Model încărcat cu succes pe", device)
except Exception as e:
    print(f"Eroare la încărcarea modelului: {e}")

@app.post("/predict")
async def predict_news(request: NewsRequest):
    if len(request.text.strip()) < 10:
        raise HTTPException(status_code=400, detail="Textul este prea scurt. Introdu minim 10 caractere.")

    encoded_dict = tokenizer(
        request.text,
        add_special_tokens=True,
        max_length=256,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )

    input_ids = encoded_dict['input_ids'].to(device)
    attention_mask = encoded_dict['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)

    logits = outputs.logits
    probabilities = F.softmax(logits, dim=1)
    
    prob_real = probabilities[0][0].item() * 100
    prob_fake = probabilities[0][1].item() * 100

    rezultat_final = "REAL" if prob_real > prob_fake else "FAKE"

    return {
        "status": "success",
        "rezultat_clasificare": rezultat_final,
        "probabilitate_real": round(prob_real, 2),
        "probabilitate_fake": round(prob_fake, 2)
    }