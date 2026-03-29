from fastapi import FastAPI
from pydantic import BaseModel, StrictStr
from app.inference import predict
import re
import emoji 

# Initialize app
app = FastAPI()

# Request schema
class TextRequest(BaseModel):
    text: StrictStr

# Root endpoint (health check)
@app.get("/")
def home():
    return {"message": "Sentiment Analysis API is running 🚀"}

# Prediction endpoint
import re
import emoji

@app.post("/predict")
def get_prediction(request: TextRequest):
    text = request.text.strip()

    # Convert emojis → text
    text = emoji.demojize(text)

    # Clean ":" and "_" from emoji text
    text = re.sub(r"[:_]", " ", text)

    # Validation (after preprocessing)
    if not re.search(r"[a-zA-Z]", text):
        return {"error": "Input must contain valid text"}

    result = predict(text)

    return {
        "input_text": request.text,     # original input
        "prediction": result["label"],
        "confidence": result["confidence"]
    }