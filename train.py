import argparse, os, numpy as np, pandas as pd, torch, time
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup, AdamW
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm
from src.dataset import load_pair_dataset
from src.relations import pair_relation_features
from src.model import TSREClassifier


def build_rel_features(df, max_len=None):
    feats = []
    vocab = None
    for a, b in zip(df["text_a"], df["text_b"]):
        f, vocab = pair_relation_features(a, b, shared_vocab=vocab)
        feats.append(f)

    # pad so all vectors same dim
    max_feat_len = max(len(f) for f in feats)
    if max_len:
        max_feat_len = max(max_feat_len, max_len)

    padded = []
    for f in feats:
        if len(f) < max_feat_len:
            f = np.concatenate([f, np.zeros(max_feat_len - len(f), dtype=np.float32)])
        padded.append(f)

    X = np.stack(padded)
    return X.astype(np.float32)


def get_token_type_ids(enc):
    """Return token_type_ids if available, otherwise zeros"""
    if isinstance(enc, dict):  # tokenizer output
        return enc.get("token_type_ids", torch.zeros_like(enc["input_ids"]))
    elif "token_type_ids" in enc:  # Dataset-like
        return enc["token_type_ids"]
    else:
        return torch.zeros_like(enc["input_ids"])


# ------------------------------------------------
# Main training
# ------------------------------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load datasets
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.val) if args.val else train_df.copy()

    # encode with tokenizer
    enc = tokenizer(
        train_df["text_a"].tolist(),
        train_df["text_b"].tolist(),
        truncation=True,
        padding="max_length",
        max_length=args.max_len,
        return_tensors="pt"
    )

    val_enc = tokenizer(
        val_df["text_a"].tolist(),
        val_df["text_b"].tolist(),
        truncation=True,
        padding="max_length",
        max_length=args.max_len,
        return_tensors="pt"
    )

    # relation features
    rel_train = build_rel_features(train_df)
    rel_val = build_rel_features(val_df, max_len=rel_train.shape[1])
    rel_dim = rel_train.shape[1]

    # model
    model = TSREClassifier(args.model, rel_dim).to(device)

    # dataloaders
    train_dl = DataLoader(TensorDataset(
        enc["input_ids"],
        get_token_type_ids(enc),
        enc["attention_mask"],
        torch.tensor(train_df["label"].values).long(),
        torch.tensor(rel_train)
    ), batch_size=args.bs, shuffle=True)

    val_dl = DataLoader(TensorDataset(
        val_enc["input_ids"],
        get_token_type_ids(val_enc),
        val_enc["attention_mask"],
        torch.tensor(val_df["label"].values).long(),
        torch.tensor(rel_val)
    ), batch_size=args.bs)

    # optimizer + scheduler
    optimizer = AdamW(model.parameters(), lr=args.lr)
    num_steps = len(train_dl) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * num_steps),
        num_training_steps=num_steps
    )

    # make unique folder for every run
    run_dir = os.path.join("checkpoints", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    best_f1 = -1

    # training loop
    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            input_ids, token_type_ids, attention_mask, labels, rel = [b.to(device) for b in batch]
            out = model(
                input_ids=input_ids,
                token_type_ids=token_type_ids,
                attention_mask=attention_mask,
                rel_feats=rel,
                labels=labels
            )
            loss = out["loss"]
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            pbar.set_postfix(loss=float(loss))

        # evaluation
        model.eval()
        all_y, all_p = [], []
        with torch.no_grad():
            for batch in val_dl:
                input_ids, token_type_ids, attention_mask, labels, rel = [b.to(device) for b in batch]
                out = model(
                    input_ids=input_ids,
                    token_type_ids=token_type_ids,
                    attention_mask=attention_mask,
                    rel_feats=rel
                )
                probs = torch.softmax(out["logits"], dim=-1)[:, 1]
                all_y += labels.cpu().tolist()
                all_p += probs.cpu().tolist()

        preds = [1 if p >= 0.5 else 0 for p in all_p]
        f1 = f1_score(all_y, preds)
        acc = accuracy_score(all_y, preds)
        print(f"Val F1={f1:.3f} Acc={acc:.3f}")

        # always save model for each epoch
        save_path = os.path.join(run_dir, f"model_epoch{epoch+1}.bin")
        torch.save(model.state_dict(), save_path)

        with open(os.path.join(run_dir, f"meta_epoch{epoch+1}.json"), "w") as f:
            f.write(pd.Series(dict(model=args.model, rel_dim=int(rel_dim))).to_json())

        # update best
        if f1 > best_f1:
            best_f1 = f1

    print("Best F1:", best_f1)

# ------------------------------------------------
# Entry point
# ------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=str, default="data/pairs_small.csv")
    ap.add_argument("--val", type=str, default="data/pairs_small.csv")
    ap.add_argument("--model", type=str, default="roberta-base")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--config", type=str, help="Path to config file", default=None)

    args = ap.parse_args()

    # agar config file di gayi hai to usse overwrite kar do
    if args.config:
        import json
        with open(args.config, "r") as f:
            cfg = json.load(f)
        for k, v in cfg.items():
            setattr(args, k, v)

    main(args)
