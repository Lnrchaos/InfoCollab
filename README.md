Infocollab: Measuring Human–AI–Tool Contribution via Compression

Overview

This repository provides a practical scaffold to estimate contribution and synergy between a human, an AI, and tools in collaborative content creation. It approximates Kolmogorov-complexity-based contribution using predictive compression: tokens that an agent can predict (given its prior knowledge) require fewer bits to encode under that agent’s oracle.

Core ideas

- Human/AI/Tool contribution: Lower code length (bits) under an agent’s oracle implies that agent “already knew” or could efficiently predict the token.
- Synergy: Measured as interaction value (Shapley interaction index) between coalitions of agents under a compression-improvement value function.

What’s included

- Simple whitespace/punctuation tokenizer
- N-gram oracles trained from provided knowledge corpora (human, AI, tools)
- Mixture oracles for coalitional prediction
- Code-length computations (bits) and contribution metrics (Shapley values and pairwise interaction)
- Token-level attribution and a small visualization utility
- A runnable demo with sample data
- Custom Transformer LM (from scratch) + training CLI and neural oracle
- Retrieval-based ToolOracle (TF-IDF from scratch)

Quick start

1) Install Python 3.10+ and dependencies:

```
pip install -r requirements.txt
```

2) Run the classic n-gram demo:

```
python -m demo.run_demo
```

Neural oracles (from-scratch Transformer)

1) Train separate oracles for human and AI knowledge (toy example):

```
python -m infocollab.cli_train --input data/sample/human_knowledge.txt --out_dir outputs/human_oracle --max_steps 200
python -m infocollab.cli_train --input data/sample/ai_knowledge.txt --out_dir outputs/ai_oracle --max_steps 200
```

2) Run the neural demo (uses trained oracles + retrieval tool oracle):

```
python -m demo.run_neural_demo
```

Design notes

- Value function: v(S) = compression_gain_bits(S) relative to a baseline (Empty or Uniform oracle). Higher is better.
- Shapley values: Allocate v(N) to agents fairly across all coalition orders.
- Interaction (synergy): Pairwise Shapley interaction index I(i,j) aggregated over subsets.
- Approximations: N-gram demo for simplicity; neural demo uses a from-scratch Transformer LM.

Extend this work

- Swap n-gram oracles with larger custom models or different architectures
- Implement partial information decomposition (PID) measures
- Add richer pre-collaboration testing to derive agent-specific corpora
- Explore per-token multi-agent attributions beyond winner-take-all

Repository structure

```
src/infocollab/
  __init__.py
  tokenization.py
  oracles.py
  compression.py
  metrics.py
  viz.py
  pretest.py
  data.py
  train.py
  neural_oracle.py
  tool_oracle.py
  nn/
    __init__.py
    model.py
data/sample/
  human_knowledge.txt
  ai_knowledge.txt
  tools_knowledge.txt
  target_document.txt
demo/
  run_demo.py
  run_neural_demo.py
outputs/  # created at runtime
```

License

MIT

Citation

If this repo helps your research or product, consider citing or linking to it.
