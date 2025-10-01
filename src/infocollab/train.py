from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .data import Vocab, build_training_sequence, make_blocks
from .nn.model import TransformerConfig, TransformerLM


def create_dataloader(token_ids: List[int], context_length: int, batch_size: int) -> DataLoader:
    X, Y = make_blocks(token_ids, context_length)
    if X.shape[0] == 0:
        raise ValueError("Not enough data to create training blocks.")
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))
    return DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)


def train_language_model(
    texts: List[str],
    vocab: Vocab,
    out_dir: str,
    context_length: int = 128,
    embedding_dim: int = 256,
    num_layers: int = 4,
    num_heads: int = 4,
    dropout: float = 0.1,
    batch_size: int = 32,
    max_steps: int = 1000,
    lr: float = 3e-4,
    device: str = "cpu",
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    tokens = build_training_sequence(texts)
    token_ids = vocab.encode(tokens)

    # Ensure sufficient length for at least one block
    # Require len(token_ids) >= context_length + 2
    if len(token_ids) < context_length + 2:
        # Clamp context length to feasible range first
        context_length = max(2, min(context_length, max(2, len(token_ids) - 2)))
        # If still too short, repeat the sequence until enough
        while len(token_ids) < context_length + 2 and len(token_ids) > 0:
            token_ids = token_ids + token_ids

    loader = create_dataloader(token_ids, context_length, batch_size)

    cfg = TransformerConfig(
        vocab_size=len(vocab),
        context_length=context_length,
        embedding_dim=embedding_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
    )
    model = TransformerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    step = 0
    model.train()
    pbar = tqdm(total=max_steps, desc="train")
    while step < max_steps:
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            _, loss = model(xb, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            pbar.set_postfix({"loss": float(loss.detach().cpu().item())})
            pbar.update(1)
            if step >= max_steps:
                break
    pbar.close()

    ckpt_path = os.path.join(out_dir, "checkpoint.pt")
    torch.save({
        "model_state": model.state_dict(),
        "config": cfg.__dict__,
    }, ckpt_path)

    vocab.save(os.path.join(out_dir, "vocab.json"))
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "steps": step,
            "context_length": context_length,
        }, f)
    return ckpt_path


def load_model(out_dir: str, device: str = "cpu") -> TransformerLM:
    ckpt = torch.load(os.path.join(out_dir, "checkpoint.pt"), map_location=device)
    cfg = TransformerConfig(**ckpt["config"])
    model = TransformerLM(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model
