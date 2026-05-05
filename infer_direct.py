import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
import torch.nn.functional as F

# Model load (pretrained roberta-base)
model_name = "roberta-base"
tokenizer = RobertaTokenizer.from_pretrained(model_name)
model = RobertaForSequenceClassification.from_pretrained(model_name, num_labels=2)

def check_plagiarism(text_a, text_b):
    inputs = tokenizer(text_a, text_b, return_tensors="pt", truncation=True, padding=True, max_length=128)
    outputs = model(**inputs)
    probs = F.softmax(outputs.logits, dim=-1)
    return {
        "not_plagiarized": float(probs[0][0]),
        "paraphrased_plagiarism": float(probs[0][1])
    }

# Example 1: plagiarism type
result1 = check_plagiarism(
    "The Taj Mahal is located in Agra, India.",
    "Agra, India is home to the famous Taj Mahal."
)
print("Example 1:", result1)

# Example 2: not plagiarism
result2 = check_plagiarism(
    "India won the cricket world cup in 2011.",
    "Transformers are used for natural language processing tasks."
)
print("Example 2:", result2)
