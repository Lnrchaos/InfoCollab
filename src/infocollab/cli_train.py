from __future__ import annotations

import argparse
import json
import os

from .data import Vocab
from .train import train_language_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a custom Transformer LM oracle")
    parser.add_argument("--input", nargs="+", help="Input text files for training", required=True)
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for model and vocab")
    parser.add_argument("--context_length", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    texts = []
    for p in args.input:
        with open(p, "r", encoding="utf-8") as f:
            texts.append(f.read())

    vocab = Vocab.build(texts)

    ckpt = train_language_model(
        texts,
        vocab,
        out_dir=args.out_dir,
        context_length=args.context_length,
        embedding_dim=args.embedding_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        lr=args.lr,
        device=args.device,
    )

    print(json.dumps({"checkpoint": ckpt, "out_dir": args.out_dir}, indent=2))


if __name__ == "__main__":
    main()
