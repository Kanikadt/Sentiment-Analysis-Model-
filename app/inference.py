import os 
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# -------------------------------
# CONFIG
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "final_roberta_model")
MAX_LEN = 256

# -------------------------------
# LOAD MODEL + TOKENIZER
# -------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# -------------------------------
# LABEL MAPPING
# -------------------------------
label_map = {
    0: "Negative",
    1: "Positive"
}

# -------------------------------
# PREDICTION FUNCTION
# -------------------------------
def predict(text: str):
    """
    Takes raw text input and returns prediction + confidence
    """

    # Tokenize input
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LEN
    )

    # Move to device
    inputs = {key: val.to(device) for key, val in inputs.items()}

    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)

    # Get prediction
    pred_class = torch.argmax(probs, dim=1).item()
    confidence = probs[0][pred_class].item()

    return {
        "label": label_map[pred_class],
        "confidence": round(confidence, 4)
    }