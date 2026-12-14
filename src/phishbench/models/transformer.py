"""Petit Transformer fine-tuné (DistilBERT) : tokenisation, inférence, entraînement.

Deux stratégies pour les emails plus longs que `max_length` tokens :
- `truncate` : seul le début est lu ;
- `chunk` : l'email est découpé en morceaux qui se chevauchent, et son score est le max
  (ou la moyenne) des scores de ses morceaux.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    set_seed,
)

from phishbench.models.chunking import aggregate_chunk_scores

logger = logging.getLogger(__name__)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
LABELS = {0: "legitimate", 1: "phishing"}


def tokenize(
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_length: int,
    strategy: str = "truncate",
    stride: int = 32,
    max_chunks: int = 8,
) -> tuple[dict[str, list[list[int]]], list[int]]:
    """Tokenise des emails ; renvoie les encodages et, pour chaque séquence, l'email d'origine."""
    if strategy not in ("truncate", "chunk"):
        raise ValueError(f"Stratégie inconnue : {strategy}")
    chunk = strategy == "chunk"
    if chunk:
        # Borne grossière en caractères : évite de tokeniser des centaines de morceaux inutiles.
        texts = [t[: max_chunks * max_length * 8] for t in texts]
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        stride=stride if chunk else 0,
        return_overflowing_tokens=chunk,
    )
    if not chunk:
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}, list(
            range(len(texts))
        )

    mapping = list(enc["overflow_to_sample_mapping"])
    keep, seen = [], {}
    for i, email in enumerate(mapping):
        seen[email] = seen.get(email, 0) + 1
        if seen[email] <= max_chunks:
            keep.append(i)
    encodings = {k: [enc[k][i] for i in keep] for k in ("input_ids", "attention_mask")}
    return encodings, [mapping[i] for i in keep]


def best_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TransformerClassifier:
    """Inférence d'un classifieur fine-tuné, avec la même interface que scikit-learn."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        config: dict[str, Any],
        device: torch.device | None = None,
    ) -> None:
        self.device = device or best_device()
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.config = config
        self.batch_size = config.get("inference", {}).get("batch_size", 32)

    @classmethod
    def load(cls, path: Path, device: torch.device | None = None) -> TransformerClassifier:
        config = json.loads((path / "phishbench.json").read_text())
        model = AutoModelForSequenceClassification.from_pretrained(path)
        return cls(model, AutoTokenizer.from_pretrained(path), config, device)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "phishbench.json").write_text(json.dumps(self.config, indent=2))

    def _chunk_scores(self, encodings: dict[str, list[list[int]]]) -> np.ndarray:
        """Probabilité de phishing de chaque séquence, par lots de longueurs voisines."""
        ids = encodings["input_ids"]
        order = np.argsort([len(x) for x in ids])
        scores = np.empty(len(ids))
        use_fp16 = self.device.type == "cuda"
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                batch_idx = order[start : start + self.batch_size]
                batch = self.tokenizer.pad(
                    {k: [encodings[k][i] for i in batch_idx] for k in encodings},
                    return_tensors="pt",
                ).to(self.device)
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=use_fp16):
                    logits = self.model(**batch).logits
                scores[batch_idx] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        return scores

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Probabilités `[légitime, phishing]` de chaque email, comme `predict_proba` de sklearn."""
        texts = list(texts)
        chunk = self.config.get("chunk", {})
        encodings, email_index = tokenize(
            self.tokenizer,
            texts,
            self.config["max_length"],
            self.config["strategy"],
            chunk.get("stride", 32),
            chunk.get("max_chunks", 8),
        )
        scores = aggregate_chunk_scores(
            email_index,
            self._chunk_scores(encodings),
            len(texts),
            chunk.get("aggregation", "max") if self.config["strategy"] == "chunk" else "max",
        )
        return np.column_stack([1 - scores, scores])


class _EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, encodings: dict[str, list[list[int]]], labels: list[int]) -> None:
        self.encodings, self.labels = encodings, labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = {k: v[i] for k, v in self.encodings.items()}
        item["labels"] = self.labels[i]
        return item


def build_trainer(
    config: dict[str, Any],
    train_texts: list[str],
    train_labels: np.ndarray,
    val_texts: list[str],
    val_labels: np.ndarray,
    output_dir: Path,
    seed: int = 42,
    max_steps: int = -1,
    logging_steps: int = 25,
) -> tuple[Trainer, PreTrainedTokenizerBase, int]:
    """Prépare le Trainer : tokenisation, modèle pré-entraîné, early stopping sur le F1 email."""
    from sklearn.metrics import f1_score, roc_auc_score

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(config["pretrained"])
    chunk = config.get("chunk", {})
    tok = {
        "max_length": config["max_length"],
        "strategy": config["strategy"],
        "stride": chunk.get("stride", 32),
        "max_chunks": chunk.get("max_chunks", 8),
    }
    train_enc, train_index = tokenize(tokenizer, train_texts, **tok)
    val_enc, val_index = tokenize(tokenizer, val_texts, **tok)
    train_ds = _EncodedDataset(train_enc, [int(train_labels[i]) for i in train_index])
    val_ds = _EncodedDataset(val_enc, [int(val_labels[i]) for i in val_index])
    logger.info("%d séquences d'entraînement pour %d emails", len(train_ds), len(train_texts))
    aggregation = chunk.get("aggregation", "max") if config["strategy"] == "chunk" else "max"

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits = torch.tensor(eval_pred.predictions)
        chunk_scores = torch.softmax(logits.float(), dim=-1)[:, 1].numpy()
        scores = aggregate_chunk_scores(val_index, chunk_scores, len(val_texts), aggregation)
        return {
            "f1": f1_score(val_labels, scores >= 0.5),
            "roc_auc": roc_auc_score(val_labels, scores),
        }

    model = AutoModelForSequenceClassification.from_pretrained(
        config["pretrained"],
        num_labels=2,
        id2label=LABELS,
        label2id={v: k for k, v in LABELS.items()},
    )
    params = dict(config["training"])
    patience = params.pop("early_stopping_patience", 2)
    if params.get("fp16") == "auto":
        params["fp16"] = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=logging_steps,
        load_best_model_at_end=True,
        greater_is_better=not params["metric_for_best_model"].endswith("loss"),
        save_total_limit=1,
        save_only_model=True,
        report_to=["mlflow"],
        seed=seed,
        max_steps=max_steps,
        disable_tqdm=False,
        **params,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    return trainer, tokenizer, len(train_ds)


def train_and_save(
    config: dict[str, Any],
    train_texts: list[str],
    train_labels: np.ndarray,
    val_texts: list[str],
    val_labels: np.ndarray,
    out_dir: Path,
    seed: int = 42,
    max_steps: int = -1,
    logging_steps: int = 25,
) -> tuple[TransformerClassifier, dict[str, Any]]:
    """Fine-tune, garde le meilleur modèle (F1 de validation) et le sauvegarde dans `out_dir`."""
    checkpoints = out_dir / "checkpoints"
    trainer, tokenizer, n_sequences = build_trainer(
        config,
        train_texts,
        train_labels,
        val_texts,
        val_labels,
        checkpoints,
        seed,
        max_steps,
        logging_steps,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - start

    # transformers 5 logue la perte d'entraînement sommée sur les étapes d'accumulation de
    # gradient (≈ 4 x 0,69 au départ avec 4 étapes) : on la ramène à une moyenne par batch
    # pour la comparer à la perte de validation. L'optimisation elle-même n'est pas affectée.
    accumulation = trainer.args.gradient_accumulation_steps
    log_history = [
        {**h, "loss": h["loss"] / accumulation} if "loss" in h else h
        for h in trainer.state.log_history
    ]

    classifier = TransformerClassifier(trainer.model, tokenizer, config)
    classifier.save(out_dir / "model")
    shutil.rmtree(checkpoints, ignore_errors=True)

    info = {
        "train_seconds": train_seconds,
        "train_sequences": n_sequences,
        "epochs_run": float(trainer.state.epoch or 0),
        "best_metric": float(trainer.state.best_metric or 0),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gpu_peak_memory_gb": (
            torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        ),
        "log_history": log_history,
    }
    return classifier, info
