from __future__ import annotations

import os
import sys

# Ensure src/ on path
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from infocollab.data import Vocab
from infocollab.train import train_language_model


def main() -> None:
    out_root = os.path.join(PROJECT_ROOT, "outputs")
    os.makedirs(out_root, exist_ok=True)

    human_text = open(os.path.join(PROJECT_ROOT, "data", "sample", "human_knowledge.txt"), "r", encoding="utf-8").read()
    ai_text = open(os.path.join(PROJECT_ROOT, "data", "sample", "ai_knowledge.txt"), "r", encoding="utf-8").read()

    # Build separate vocabs for each oracle (you may also share a joint vocab)
    hv = Vocab.build([human_text])
    av = Vocab.build([ai_text])

    print("Training human oracle (tiny run)...")
    train_language_model(
        texts=[human_text],
        vocab=hv,
        out_dir=os.path.join(out_root, "human_oracle"),
        max_steps=50,
        device="cpu",
        context_length=64,
        embedding_dim=128,
        num_layers=2,
        num_heads=2,
        batch_size=16,
    )

    print("Training AI oracle (tiny run)...")
    train_language_model(
        texts=[ai_text],
        vocab=av,
        out_dir=os.path.join(out_root, "ai_oracle"),
        max_steps=50,
        device="cpu",
        context_length=64,
        embedding_dim=128,
        num_layers=2,
        num_heads=2,
        batch_size=16,
    )

    print("Done training sample oracles.")


if __name__ == "__main__":
    main()
