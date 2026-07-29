"""BanglishBERT fine-tuning with standard and class-weighted cross-entropy.

Implements Sections 3.10-3.11 and Table 3.10 of the thesis:

* Base model: ``csebuetnlp/banglishbert`` loaded from a pinned revision.
* BertTokenizer, max_length=160, dynamic padding.
* AdamW, lr=2e-5, weight_decay=0.01, 10% linear warm-up, 3 epochs.
* Standard cross-entropy (Eq. 3.11) vs. class-weighted cross-entropy (Eq. 3.12).
* Checkpoint selection by validation Macro-F1.

This module requires ``torch``, ``transformers``, and ``datasets`` (see
requirements-training.txt); they are optional/heavy dependencies and are
only imported lazily inside the functions below so the rest of the package
(evaluation, business-insight synthesis, dashboard) stays lightweight.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emotion_aware_mining.config import BANGLISHBERT_CONFIG, BanglishBertConfig


def compute_class_weights(labels: Sequence[int], num_classes: int) -> np.ndarray:
    """Inverse-frequency class weights computed from the training labels only.

    w_k = N / (K * n_k), matching the intent of Eq. 3.12: less frequent
    classes receive proportionally larger weight in the loss.
    """

    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0  # guard against unseen classes in a fold
    total = counts.sum()
    weights = total / (num_classes * counts)
    return weights


@dataclass
class TokenizedDataset:
    """Minimal HF-`datasets`-compatible container built lazily to avoid a hard torch/transformers dependency."""

    encodings: dict
    labels: Sequence[int]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        import torch

        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def load_tokenizer_and_model(num_labels: int, config: BanglishBertConfig = BANGLISHBERT_CONFIG):
    """Loads the pinned BanglishBERT tokenizer and sequence-classification head."""

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, revision=config.model_revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        revision=config.model_revision,
        num_labels=num_labels,
    )
    return tokenizer, model


def tokenize_texts(tokenizer, texts: Sequence[str], config: BanglishBertConfig = BANGLISHBERT_CONFIG) -> dict:
    return tokenizer(
        list(texts),
        truncation=True,
        max_length=config.max_sequence_length,
        padding=False,  # dynamic padding is handled by the data collator at batch time
    )


def build_training_arguments(output_dir: str, config: BanglishBertConfig = BANGLISHBERT_CONFIG):
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=output_dir,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        num_train_epochs=config.num_train_epochs,
        fp16=config.fp16,
        seed=config.seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to=[],
    )


def build_compute_metrics():
    """Returns a `compute_metrics` callback reporting accuracy, balanced accuracy, and Macro-F1."""

    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "balanced_accuracy": balanced_accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average="macro"),
        }

    return compute_metrics


class WeightedLossTrainer:
    """HF `Trainer` subclass applying class-weighted cross-entropy (Eq. 3.12).

    Constructed lazily (as a factory function rather than a module-level
    subclass) so importing this module never requires `transformers`/`torch`
    to be installed.
    """

    @staticmethod
    def create(class_weights: np.ndarray | None, **trainer_kwargs):
        import torch
        from torch import nn
        from transformers import Trainer

        class _Trainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                logits = outputs.logits
                if class_weights is not None:
                    weight_tensor = torch.tensor(class_weights, dtype=logits.dtype, device=logits.device)
                    loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)
                else:
                    loss_fn = nn.CrossEntropyLoss()
                loss = loss_fn(logits, labels)
                return (loss, outputs) if return_outputs else loss

        return _Trainer(**trainer_kwargs)


def train_banglishbert(
    train_dataset,
    validation_dataset,
    num_labels: int,
    output_dir: str,
    class_weights: np.ndarray | None = None,
    config: BanglishBertConfig = BANGLISHBERT_CONFIG,
):
    """Fine-tunes BanglishBERT once, with or without class weighting.

    Pass `class_weights=None` for the standard configuration (Eq. 3.11), or
    the output of `compute_class_weights(...)` for the weighted
    configuration (Eq. 3.12). Both calls otherwise share every
    hyperparameter, tokenizer, checkpoint, and random seed (Sec. 3.11.3).
    """

    from transformers import DataCollatorWithPadding

    tokenizer, model = load_tokenizer_and_model(num_labels=num_labels, config=config)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    training_args = build_training_arguments(output_dir=output_dir, config=config)

    trainer = WeightedLossTrainer.create(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics(),
    )
    trainer.train()
    return trainer
