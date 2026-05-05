
import argparse, json, os, numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix
from src.dataset import load_pair_dataset
from src.relations import pair_relation_features
from src.model import TSREClassifier

def build_rel_features(df, shared_vocab=None, target_dim=None):
    feats = []
    vocab = shared_vocab
    for a,b in zip(df["text_a"], df["text_b"]):
        f, vocab = pair_relation_features(a,b, shared_vocab=vocab)
        feats.append(f)
    X = np.stack(feats).astype(np.float32)
    if target_dim and X.shape[1] < target_dim:
        pad = np.zeros((X.shape[0], target_dim - X.shape[1]), dtype=np.float32)
        X = np.concatenate([X, pad], axis=1)
    return X, vocab

def main(args):
    meta = json.load(open(os.path.join(args.ckpt,"meta.json")))
    model = TSREClassifier(meta["model"], int(meta["rel_dim"]))
    model.load_state_dict(torch.load(os.path.join(args.ckpt,"pytorch_model.bin"), map_location="cpu"))
    model.eval()

    df = pd.read_csv(args.data)
    enc, _ = load_pair_dataset(args.data, meta["model"], 256)
    X_rel, _ = build_rel_features(df, target_dim=int(meta["rel_dim"]))

    dl = DataLoader(TensorDataset(enc["input_ids"], enc.get("token_type_ids", torch.zeros_like(enc["input_ids"])), enc["attention_mask"], torch.tensor(df["label"].values).long(), torch.tensor(X_rel)), batch_size=8)

    all_y, all_p = [], []
    with torch.no_grad():
        for batch in dl:
            input_ids, token_type_ids, attention_mask, labels, rel = [b for b in batch]
            out = model(input_ids=input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask, rel_feats=rel)
            probs = torch.softmax(out["logits"], dim=-1)[:,1]
            all_y += labels.numpy().tolist()
            all_p += probs.numpy().tolist()

    preds = [1 if p>=0.5 else 0 for p in all_p]
    print(classification_report(all_y, preds, digits=3))
    print("Confusion matrix:\n", confusion_matrix(all_y, preds))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/pairs_small.csv")
    ap.add_argument("--ckpt", type=str, default="checkpoints/best")
    args = ap.parse_args()
    main(args)
