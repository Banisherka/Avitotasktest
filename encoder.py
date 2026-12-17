"""Binary price classification with cointegrated/rubert-tiny2.

Each text starts with the category and marks one candidate with [ and ].
RUBERT_PATH optionally points to a local copy of the base checkpoint.
"""

import os
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
import torch
from transformers import (
    BertForSequenceClassification,
    BertTokenizerFast,
    get_linear_schedule_with_warmup,
)

BASE = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
MAX_LEN = 128
BATCH = 64
EPOCHS = 3


@dataclass
class Encoder:
    tokenizer: BertTokenizerFast
    net: BertForSequenceClassification


def _read(source: str | Path, local: bool) -> Encoder:
    options = {"local_files_only": True} if local else {"revision": REVISION, "token": False}
    tokenizer = BertTokenizerFast.from_pretrained(source, **options)
    net = BertForSequenceClassification.from_pretrained(
        source, use_safetensors=True, num_labels=2, **options
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return Encoder(tokenizer, net.to(device).eval())


def _encode(tokenizer: BertTokenizerFast, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    left, right = tokenizer.convert_tokens_to_ids(["[", "]"])
    ids = np.full((len(texts), MAX_LEN), tokenizer.pad_token_id, dtype=np.int32)
    types = np.zeros_like(ids)
    # Keep a short prefix for the category, then center long contexts on the price.
    prefix = 8
    window = MAX_LEN - prefix - 2
    for offset in range(0, len(texts), 512):
        rows = tokenizer(
            texts[offset : offset + 512], add_special_tokens=False,
            return_attention_mask=False, return_token_type_ids=False,
        ).input_ids
        for i, row in enumerate(rows, offset):
            start = row.index(left)
            end = row.index(right, start + 1)
            if end - start + 1 > window:
                # Keep both markers even for abnormally long input. Only model
                # features are shortened. The output is sliced from the source.
                row = row[:start + window - 1] + row[end:]
                end = start + window - 1
            if len(row) > MAX_LEN - 2:
                keep = min(start, prefix)
                width = MAX_LEN - keep - 2
                shift = min(max((start + end + 1 - width) // 2, keep), len(row) - width)
                row = row[:keep] + row[shift : shift + width]
                start = row.index(left)
                end = row.index(right, start + 1)
            ids[i, : len(row) + 2] = [tokenizer.cls_token_id, *row, tokenizer.sep_token_id]
            # The second BERT segment isolates the price from other numbers in the chat.
            types[i, start + 2 : end + 1] = 1
    return ids, types


def _batches(model: Encoder, texts: list[str], epochs: int, seed: int | None):
    ids, types = _encode(model.tokenizer, texts)
    lengths = (ids != model.tokenizer.pad_token_id).sum(axis=1)
    order = np.arange(len(texts))
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        if seed is not None:
            rng.shuffle(order)
        for offset in range(0, len(texts), BATCH):
            idx = order[offset : offset + BATCH]
            width = int(lengths[idx].max())
            tokens = torch.as_tensor(ids[idx, :width], device=model.net.device)
            yield idx, {
                "input_ids": tokens,
                "token_type_ids": torch.as_tensor(types[idx, :width], device=model.net.device),
                "attention_mask": tokens != model.tokenizer.pad_token_id,
            }


def fit(texts: list[str], labels: list[int], seed: int = 42) -> Encoder:
    if not texts or len(texts) != len(labels) or not set(labels) <= {0, 1}:
        raise ValueError("Expected nonempty texts and one binary label per text")
    torch.manual_seed(seed)
    directory = os.environ.get("RUBERT_PATH")
    model = _read(directory or BASE, local=bool(directory))
    net = model.net.train()
    gpu = net.device.type == "cuda"
    bf16 = gpu and torch.cuda.is_bf16_supported()
    optimizer = torch.optim.AdamW(
        [{"params": net.bert.parameters(), "lr": 5e-5},
         {"params": net.classifier.parameters(), "lr": 3e-4}],
        weight_decay=0.01, fused=gpu,
    )
    steps = EPOCHS * ceil(len(texts) / BATCH)
    schedule = get_linear_schedule_with_warmup(optimizer, int(steps * 0.06), steps)
    y = np.asarray(labels, dtype=np.int64)
    for idx, batch in _batches(model, texts, EPOCHS, seed):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(net.device.type, dtype=torch.bfloat16, enabled=bf16):
            loss = net(**batch, labels=torch.as_tensor(y[idx], device=net.device)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    net.eval()
    return model


@torch.inference_mode()
def predict(model: Encoder, texts: list[str]) -> np.ndarray:
    scores = np.empty(len(texts), dtype=np.float32)
    for idx, batch in _batches(model, texts, 1, None):
        scores[idx] = model.net(**batch).logits.softmax(dim=1)[:, 1].cpu().numpy()
    return scores


def save(model: Encoder, path: Path) -> None:
    model.net.save_pretrained(path, safe_serialization=True)
    model.tokenizer.save_pretrained(path)


def load(path: Path) -> Encoder:
    return _read(path, local=True)
