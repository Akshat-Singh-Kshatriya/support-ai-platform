"""Fine-tune the embedding model so tickets about the same problem sit close together.

Loss: MultipleNegativesRankingLoss. Each new ticket must pick its own original out of
all the originals in the batch. The best epoch is chosen on the validation split only.
"""
import torch
from datasets import Dataset
from pairs import load, rank, recall
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers
from transformers import TrainerCallback

from app.search import BASE_MODEL, TUNED_MODEL


def main() -> None:
    text, corpus, pairs = load()
    model = SentenceTransformer(BASE_MODEL)
    model.max_seq_length = 256
    best = {"r": recall(rank(model, text, corpus, pairs["val"]), pairs["val"], 5), "epoch": 0}
    print(f"{len(pairs['train'])} training pairs. Validation Recall@5 before training: {best['r']:.3f}", flush=True)
    model.save(str(TUNED_MODEL))

    class KeepBest(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kw):
            r = recall(rank(model, text, corpus, pairs["val"]), pairs["val"], 5)
            print(f"epoch {round(state.epoch)}: validation Recall@5 {r:.3f}", flush=True)
            if r > best["r"]:
                best.update(r=r, epoch=round(state.epoch))
                model.save(str(TUNED_MODEL))
            model.train()

    data = Dataset.from_list([{"anchor": text[q], "positive": text[o]} for q, o in pairs["train"]])
    args = SentenceTransformerTrainingArguments(
        output_dir=str(TUNED_MODEL.parent / "tmp"), num_train_epochs=4, per_device_train_batch_size=64,
        learning_rate=3e-5, warmup_steps=30, fp16=torch.cuda.is_available(), seed=0,
        batch_sampler=BatchSamplers.NO_DUPLICATES, save_strategy="no", report_to="none",
        logging_strategy="no", disable_tqdm=True)
    SentenceTransformerTrainer(model=model, args=args, train_dataset=data, callbacks=[KeepBest()],
                               loss=MultipleNegativesRankingLoss(model)).train()
    print(f"kept epoch {best['epoch']} (validation Recall@5 {best['r']:.3f})")


if __name__ == "__main__":
    main()
