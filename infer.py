
import argparse, json, os, numpy as np, torch
from transformers import AutoTokenizer
from src.model import TSREClassifier
from src.relations import pair_relation_features

def load_ckpt(ckpt_dir):
    meta_path = os.path.join(ckpt_dir, "meta.json")
    model_path = os.path.join(ckpt_dir, "pytorch_model.bin")
    meta = json.load(open(meta_path))
    model = TSREClassifier(meta["model"], int(meta["rel_dim"]))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    tok = AutoTokenizer.from_pretrained(meta["model"], use_fast=True)
    model.eval()
    return model, tok

def predict(model, tok, text_a, text_b):
    enc = tok(text_a, text_b, truncation=True, max_length=256, padding="max_length", return_tensors="pt")
    rel, _ = pair_relation_features(text_a, text_b)
    rel = torch.tensor(rel, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], token_type_ids=enc.get("token_type_ids"), rel_feats=rel)
        probs = torch.softmax(out["logits"], dim=-1).squeeze().tolist()
    return {"not_plagiarized": probs[0], "paraphrased_plagiarism": probs[1]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/best")
    ap.add_argument("--text_a", type=str, required=True)
    ap.add_argument("--text_b", type=str, required=True)
    args = ap.parse_args()
    model, tok = load_ckpt(args.ckpt)
    res = predict(model, tok, args.text_a, args.text_b)
    print(res)
