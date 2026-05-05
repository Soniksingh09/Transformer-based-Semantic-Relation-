
# T-SRE (Lite): Transformer + Semantic Relation Features for Paraphrased Plagiarism

This is a **student-friendly, minimal** implementation inspired by the paper
**"T-SRE: Transformer-based Semantic Relation extraction for contextual paraphrased plagiarism detection" (2024)**.

> Goal: combine **Transformer sentence-pair classification** with **lightweight semantic-relation features**
(subject–verb–object triples and dependency relations) to better flag contextual paraphrased plagiarism.

## What you get
- `src/model.py`: RoBERTa-based classifier whose [CLS] embedding is **fused** with relation features.
- `src/relations.py`: extracts simple SVO/dependency features via spaCy.
- `src/dataset.py`: csv loader and tokenization.
- `train.py`, `evaluate.py`, `infer.py`: train, evaluate and run predictions.
- `data/pairs_small.csv`: tiny demo dataset to test the pipeline.

## Quickstart

```bash
# 1) Create environment (recommended)
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)

# 2) Install deps
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 3) Train on the toy data
python train.py --train data/pairs_small.csv --val data/pairs_small.csv --model roberta-base --epochs 1

# 4) Evaluate
python evaluate.py --data data/pairs_small.csv --ckpt checkpoints/best

# 5) Try inference
python infer.py --ckpt checkpoints/best \  --text_a "This research investigates using Transformers to extract semantic relations to detect paraphrased plagiarism." \  --text_b "The study explores transformer models for semantic relation extraction in plagiarism detection."
```

## Dataset format
CSV with columns:
- `text_a`: source/original sentence/segment
- `text_b`: suspicious/compared sentence/segment
- `label`: 1 if paraphrased/plagiarized, else 0

## How it works (short)
1. A Transformer (e.g., `roberta-base`) encodes the **pair** (`text_a`, `text_b`) using a classification head.
2. We extract **semantic relation features** (subject–verb–object, dependencies) from each text using spaCy,
   convert them to vectors (bag-of-relations + pooled verb embeddings).
3. We **concatenate** the CLS embedding with the relation feature vector, then classify with a small MLP.

This simple fusion mimics the T-SRE idea: using **semantic relations** to supply structure/context beyond surface text,
so paraphrases with reordered words or synonyms can still be caught.

## Notes
- The toy dataset is super small—accuracy will vary. Replace it with your own data to get real results.
- Works for **sentence pairs**. For documents, slide a window over sentences and take the max score or average.
- For a *very short* student project, train 1–3 epochs and include sample predictions + confidence.
