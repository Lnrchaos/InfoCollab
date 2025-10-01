from __future__ import annotations

import os
from typing import List, Mapping

import matplotlib.pyplot as plt
import seaborn as sns


def plot_token_attribution(tokens: List[str], owners: List[str], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    unique_owners = list(dict.fromkeys(owners))
    palette = sns.color_palette("Set2", n_colors=max(3, len(unique_owners)))
    owner_to_color = {o: palette[i % len(palette)] for i, o in enumerate(unique_owners)}

    fig, ax = plt.subplots(figsize=(max(8, len(tokens) * 0.15), 2.5))
    x = list(range(len(tokens)))
    y = [1] * len(tokens)

    for i, (tok, own) in enumerate(zip(tokens, owners)):
        color = owner_to_color.get(own, (0.7, 0.7, 0.7))
        ax.bar(i, 1, color=color, edgecolor="none")

    ax.set_xticks(x)
    # Truncate long tokens in labels
    labels = [t if len(t) <= 12 else (t[:10] + "…") for t in tokens]
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticks([])
    ax.set_xlim(-0.5, len(tokens) - 0.5)
    ax.set_title("Per-token owner attribution")

    # Legend
    handles = []
    for own, color in owner_to_color.items():
        handles.append(plt.Rectangle((0, 0), 1, 1, color=color))
    ax.legend(handles, list(owner_to_color.keys()), loc="upper right", frameon=False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
