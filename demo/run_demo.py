from __future__ import annotations

import os
import sys
from typing import Dict, List

# Ensure src/ is on sys.path for local imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from infocollab.tokenization import tokenize
from infocollab.oracles import NGramOracle, UniformOracle, MixtureOracle
from infocollab.compression import (
    code_length_bits,
    build_uniform_baseline_vocab,
    coalition_value_bits_saved,
)
from infocollab.metrics import build_coalition_values, shapley_values, shapley_interaction_pair, per_token_owner
from infocollab.viz import plot_token_attribution


DATA_DIR = os.path.join(PROJECT_ROOT, "data", "sample")
OUTPUTS = os.path.join(PROJECT_ROOT, "outputs")


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def main() -> None:
    os.makedirs(OUTPUTS, exist_ok=True)

    human_text = load_text(os.path.join(DATA_DIR, "human_knowledge.txt"))
    ai_text = load_text(os.path.join(DATA_DIR, "ai_knowledge.txt"))
    tools_text = load_text(os.path.join(DATA_DIR, "tools_knowledge.txt"))
    target_text = load_text(os.path.join(DATA_DIR, "target_document.txt"))

    target_tokens = tokenize(target_text)

    human = NGramOracle(n=3, alpha=0.5).fit_from_text(human_text)
    ai = NGramOracle(n=3, alpha=0.5).fit_from_text(ai_text)
    tools = NGramOracle(n=3, alpha=0.5).fit_from_text(tools_text)

    # Baseline uniform over union vocabulary plus target tokens
    vocab = build_uniform_baseline_vocab(human.vocabulary(), ai.vocabulary(), tools.vocabulary(), target_tokens)
    baseline = UniformOracle(vocab)

    players = {"human": human, "ai": ai, "tools": tools}

    # Coalition values
    values = build_coalition_values(target_tokens, players, baseline)

    # Shapley values
    player_list = list(players.keys())
    phi = shapley_values(player_list, values)

    # Pairwise interactions
    interactions: Dict[str, float] = {}
    for i in range(len(player_list)):
        for j in range(i + 1, len(player_list)):
            a, b = player_list[i], player_list[j]
            interactions[f"{a}~{b}"] = shapley_interaction_pair(player_list, values, a, b)

    # Per token owners
    owners = per_token_owner(target_tokens, players, baseline)

    # Report
    print("Target tokens:")
    print(target_tokens)
    print()

    # Total compression under grand coalition
    grand = MixtureOracle(list(players.values()))
    total_bits, _ = code_length_bits(target_tokens, grand)
    base_bits, _ = code_length_bits(target_tokens, baseline)
    gain = base_bits - total_bits

    print(f"Baseline bits: {base_bits:.2f}")
    print(f"Grand coalition bits: {total_bits:.2f}")
    print(f"Compression gain (grand vs baseline): {gain:.2f} bits")
    print()

    print("Shapley contributions (bits saved):")
    for p in player_list:
        print(f"  {p}: {phi[p]:.2f}")
    print()

    print("Pairwise interactions (synergy, bits):")
    for k, v in interactions.items():
        print(f"  {k}: {v:.2f}")
    print()

    # Visualization
    out_png = os.path.join(OUTPUTS, "attribution.png")
    plot_token_attribution(target_tokens, owners, out_png)
    print(f"Saved attribution plot to: {out_png}")


if __name__ == "__main__":
    main()
