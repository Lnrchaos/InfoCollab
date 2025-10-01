from __future__ import annotations

import os
import sys
from typing import Dict

# Ensure src on path
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from infocollab.tokenization import tokenize
from infocollab.data import Vocab
from infocollab.train import load_model
from infocollab.neural_oracle import NeuralOracle
from infocollab.tool_oracle import ToolOracle
from infocollab.oracles import UniformOracle, MixtureOracle
from infocollab.compression import code_length_bits, build_uniform_baseline_vocab
from infocollab.metrics import build_coalition_values, shapley_values, shapley_interaction_pair, per_token_owner
from infocollab.viz import plot_token_attribution


def main() -> None:
    # Expect pre-trained oracles directories
    human_dir = os.path.join(PROJECT_ROOT, "outputs", "human_oracle")
    ai_dir = os.path.join(PROJECT_ROOT, "outputs", "ai_oracle")
    tools_corpus = [
        open(os.path.join(PROJECT_ROOT, "data", "sample", "tools_knowledge.txt"), "r", encoding="utf-8").read()
    ]
    target_text = open(os.path.join(PROJECT_ROOT, "data", "sample", "target_document.txt"), "r", encoding="utf-8").read()
    target_tokens = tokenize(target_text)

    # Load models and vocabs
    hv = Vocab.load(os.path.join(human_dir, "vocab.json"))
    av = Vocab.load(os.path.join(ai_dir, "vocab.json"))
    human_model = load_model(human_dir)
    ai_model = load_model(ai_dir)

    human = NeuralOracle(human_model, hv)
    ai = NeuralOracle(ai_model, av)

    tools = ToolOracle(tools_corpus)

    vocab = build_uniform_baseline_vocab(human.vocabulary(), ai.vocabulary(), tools.vocabulary(), target_tokens)
    baseline = UniformOracle(vocab)

    players = {"human": human, "ai": ai, "tools": tools}

    values = build_coalition_values(target_tokens, players, baseline)
    player_list = list(players.keys())
    phi = shapley_values(player_list, values)

    interactions: Dict[str, float] = {}
    for i in range(len(player_list)):
        for j in range(i + 1, len(player_list)):
            a, b = player_list[i], player_list[j]
            interactions[f"{a}~{b}"] = shapley_interaction_pair(player_list, values, a, b)

    owners = per_token_owner(target_tokens, players, baseline)

    grand = MixtureOracle(list(players.values()))
    total_bits, _ = code_length_bits(target_tokens, grand)
    base_bits, _ = code_length_bits(target_tokens, baseline)
    gain = base_bits - total_bits

    print(f"Baseline bits: {base_bits:.2f}")
    print(f"Grand coalition bits: {total_bits:.2f}")
    print(f"Compression gain (grand vs baseline): {gain:.2f} bits")

    print("Shapley contributions (bits saved):")
    for p in player_list:
        print(f"  {p}: {phi[p]:.2f}")

    print("Pairwise interactions (synergy, bits):")
    for k, v in interactions.items():
        print(f"  {k}: {v:.2f}")

    out_png = os.path.join(PROJECT_ROOT, "outputs", "neural_attribution.png")
    plot_token_attribution(target_tokens, owners, out_png)
    print(f"Saved neural attribution plot to: {out_png}")


if __name__ == "__main__":
    main()
