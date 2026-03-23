import torch
from model import get_model

tokenizer, model = get_model()
model.load_state_dict(torch.load("model.pt"))
model.eval()

def predict(s1, s2):
    inputs = tokenizer(
        s1, s2,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        pred = torch.argmax(logits, dim=1).item()

    return "Similar" if pred == 1 else "Not Similar"

# Test
print(predict("I love AI", "I enjoy machine learning"))