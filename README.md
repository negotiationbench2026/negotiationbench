# NegotiationBench

**Measuring Value Creation from Issue-Space Expansion**

NegotiationBench is the first benchmark for evaluating agents in
**generative negotiation** — settings where the issue space expands
endogenously during interaction, not fixed ex ante.

> Author information withheld for double-blind review.

---

## Overview

Standard negotiation benchmarks assume a fixed issue space (Fixed Space
Assumption, FSA). NegotiationBench introduces:

- **CS\*** (creative surplus): a closed-form ground-truth quantity measuring
  the maximum joint value achievable through issue-space expansion.
- **CSDR** (Creative Surplus Discovery Rate): a normalized metric that
  quantifies how much latent value an agent realizes.
- **2160 instances** across 6 domains × 4 DL sizes × 3 CS levels × 10 seeds.
- **10 agents** spanning heuristic, bandit, RL, and LLM paradigms.
- **3 opponents** covering the full rationality spectrum (T6/T7/T10).

---

## Installation

```bash
git clone https://github.com/negotiationbench2026/negotiationbench
cd negotiationbench
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Quick Start

```bash
# Run a small experiment (ECB vs T6, river_valley domain)
python scripts/run_eval.py \
  --agents T2 ECB \
  --domains river_valley \
  --cs-levels medium \
  --seeds 0 1 2 \
  --opponent T6 \
  --max-rounds 30

# Generate all 2160 instances
python scripts/generate_instances.py --output data/instances

# Reproduce Table 2 (main results)
python scripts/run_eval.py \
  --agents T2 T3 Nash-seeking ECB ECB-eager ECB-random ECB-late UCB-expand Ack-weighted \
  --cs-levels low medium high \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --opponent T6 --max-rounds 30

# T10 (rational opponent, β=0.5)
python scripts/run_eval.py \
  --agents ECB ECB-eager ECB-random ECB-late UCB-expand Ack-weighted \
  --cs-levels low medium high \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --opponent T10 --t10-cost-mult 0.5 --max-rounds 30
```

See [QUICKSTART.md](QUICKSTART.md) for full instructions.

---

## Package Structure

```
negotiationbench/
├── negotiationbench/
│   ├── core/          # CS* computation, protocol, instance generation
│   ├── agents/        # ECB, UCB-Expand, Ack-Weighted, RL, LLM agents
│   ├── domains/       # 6 bilateral negotiation domains + opponent library
│   └── eval/          # Metrics (CSDR, AR, SW), runner, leaderboard
├── scripts/
│   ├── generate_instances.py
│   ├── run_eval.py
│   ├── run_rl_train.py
│   └── compute_leaderboard.py
├── tests/             # 102 unit tests
├── pyproject.toml
├── LICENSE            # MIT
├── README.md
└── QUICKSTART.md
```

---

## Dataset

Instances are hosted on HuggingFace Datasets:
`[URL withheld for double-blind review]`

Each instance is a JSON file containing:
- Utility space (nonlinear constraint model)
- Bonus functions for all latent issues
- Expansion costs
- CS level metadata

---

## Key Results

| Agent | T6 CSDR | T10 CSDR |
|-------|---------|----------|
| ECB | 0.676 | 0.133 |
| UCB-Expand | 0.989 | 0.359 |
| Ack-Weighted | 0.578 | 0.236 |
| RL-REINFORCE | 0.000 | 0.000 |
| Fixed-space (T2/T3) | 0.000 | 0.000 |

RL collapses to CSDR=0 despite non-zero surplus, exposing a
credit-assignment phenomenon in expansion decisions.

---

## License

MIT License — see [LICENSE](LICENSE).
Author information withheld for double-blind review.
Camera-ready: replace with actual author information.
