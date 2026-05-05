import os
import pandas as pd
import torch
from transformers import AutoTokenizer
from src.model import TSREClassifier
from src.relations import pair_relation_features
import numpy as np
import datetime

# ------------------------------------------------
# Build relation features with fixed dimension
# ------------------------------------------------
def build_rel_features_fixed(df, target_dim):
    rel_list = []

    for a, b in zip(df["text_a"], df["text_b"]):
        vec, _ = pair_relation_features(a, b)  # full-length vector

        # PAD or TRUNCATE to match saved rel_dim
        if len(vec) < target_dim:
            pad = np.zeros(target_dim - len(vec), dtype=np.float32)
            vec = np.concatenate([vec, pad])
        elif len(vec) > target_dim:
            vec = vec[:target_dim]

        rel_list.append(vec)

    return np.stack(rel_list).astype(np.float32)

# ------------------------------------------------
# Batch prediction function
# ------------------------------------------------
def batch_predict(csv_file, tokenizer, model):
    df = pd.read_csv(csv_file)

    # Encode text pairs
    enc = tokenizer(
        df["text_a"].tolist(),
        df["text_b"].tolist(),
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt"
    )

    # Build fixed-size relation features
    rel = build_rel_features_fixed(df, target_dim=model.rel_dim)
    rel = torch.tensor(rel, dtype=torch.float32)

    # Run the model
    model.eval()
    with torch.no_grad():
        out = model(
            input_ids=enc["input_ids"],
            token_type_ids=enc.get("token_type_ids", torch.zeros_like(enc["input_ids"])),
            attention_mask=enc["attention_mask"],
            rel_feats=rel
        )

        probs = torch.softmax(out["logits"], dim=-1)[:, 1]
        preds = (probs >= 0.5).int().tolist()

    df["pred_score"] = probs.tolist()
    df["pred_label"] = preds
    return df

# ------------------------------------------------
# Main
# ------------------------------------------------
if __name__ == "__main__":
    # Load tokenizer + model
    model_name = "roberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Load saved checkpoint metadata
    meta = pd.read_json("checkpoints/best/meta.json", typ="series")

    model = TSREClassifier(meta["model"], int(meta["rel_dim"]))
    model.load_state_dict(torch.load("checkpoints/best/pytorch_model.bin", map_location="cpu"))

    # Run prediction on dataset
    df_out = batch_predict("data/real_dataset.csv", tokenizer, model)

    # Save results
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = f"results/predictions_{timestamp}.csv"
    df_out.to_csv(out_file, index=False)

    print(f"✅ Predictions saved to {out_file}")
    print(df_out.to_string())

