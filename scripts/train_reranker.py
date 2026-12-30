"""Fine-tune a cross-encoder that reads the new ticket and a candidate together.

Negatives are "hard": tickets our own search ranked highly that are not the original.
"""
import random

import numpy as np
import torch
from datasets import Dataset
from pairs import load, rank, recall
from sentence_transformers import CrossEncoder, SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

from app.search import RERANKER, TUNED_MODEL

NEGATIVES = 4


def reorder(ce, text, top, pairs):
    flat = [(text[q], text[int(c)]) for t, (q, _) in zip(top, pairs) for c in t]
    s = np.asarray(ce.predict(flat, batch_size=128, show_progress_bar=False)).reshape(top.shape)
    return np.take_along_axis(top, (-s).argsort(1), 1)


def main() -> None:
    random.seed(0)
    text, corpus, pairs = load()
    emb = SentenceTransformer(str(TUNED_MODEL))
    emb.max_seq_length = 256
    rows = []
    for t, (q, o) in zip(rank(emb, text, corpus, pairs["train"]), pairs["train"]):
        rows.append({"a": text[q], "b": text[o], "label": 1.0})
        rows += [{"a": text[q], "b": text[int(n)], "label": 0.0}
                 for n in random.sample([c for c in t if c != o], NEGATIVES)]
    val = rank(emb, text, corpus, pairs["val"])
    print(f"validation without reranker: R@1 {recall(val, pairs['val'], 1):.3f} R@5 {recall(val, pairs['val'], 5):.3f}")
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", max_length=320)
    before = reorder(ce, text, val, pairs["val"])
    print(f"validation, untrained reranker: R@1 {recall(before, pairs['val'], 1):.3f} "
          f"R@5 {recall(before, pairs['val'], 5):.3f}", flush=True)
    args = CrossEncoderTrainingArguments(
        output_dir=str(RERANKER.parent / "tmp"), num_train_epochs=2, per_device_train_batch_size=64,
        learning_rate=3e-5, warmup_steps=50, fp16=torch.cuda.is_available(), seed=0, save_strategy="no",
        report_to="none", logging_strategy="no", disable_tqdm=True)
    loss = BinaryCrossEntropyLoss(ce, pos_weight=torch.tensor(float(NEGATIVES)))
    CrossEncoderTrainer(model=ce, args=args, train_dataset=Dataset.from_list(rows), loss=loss).train()
    after = reorder(ce, text, val, pairs["val"])
    print(f"validation, trained reranker: R@1 {recall(after, pairs['val'], 1):.3f} "
          f"R@5 {recall(after, pairs['val'], 5):.3f}")
    ce.save_pretrained(str(RERANKER))


if __name__ == "__main__":
    main()
