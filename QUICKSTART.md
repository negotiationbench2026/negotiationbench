# NegotiationBench Quick Start Guide

**Environment:** macOS (Apple Silicon / Intel)  
**Requirements:** Python 3.9+, pip

---

## 0. Prerequisites

```bash
python3 --version

cd /path/to/negotiationbench
ls
```

You should see:
```
LICENSE
README.md
pyproject.toml
negotiationbench/
scripts/
tests/
```

---

## 1. Setup Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

---

## 2. Run Tests

```bash
python -m pytest tests/ -v
```

All tests should pass.

---

## 3. Generate Instances

```bash
# Quick test (small)
python scripts/generate_instances.py \
  --dl-size 9 \
  --domains river_valley \
  --cs-levels medium \
  --seeds 0 1 2

# Full benchmark (720 instances)
python scripts/generate_instances.py --dl-size 3 6 9 12
```

---

## 4. Run Experiments

```bash
# Table 2 main results (T6)
python scripts/run_eval.py \
  --agents T2 T3 Nash-seeking ECB ECB-eager ECB-random ECB-late UCB-expand Ack-weighted \
  --cs-levels low medium high \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --opponent T6 --max-rounds 30

# T10 rational opponent
python scripts/run_eval.py \
  --agents ECB ECB-eager ECB-random ECB-late UCB-expand Ack-weighted \
  --cs-levels low medium high \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --opponent T10 --t10-cost-mult 0.5 --max-rounds 30
```

---

## 5. Check Results

```bash
python scripts/compute_leaderboard.py
python scripts/compute_leaderboard.py --filter-cs medium
python scripts/compute_leaderboard.py --filter-domain river_valley
python scripts/compute_leaderboard.py --filter-agent ECB
```

---

## 6. Common Errors

### `No module named negotiationbench`
```bash
source .venv/bin/activate
pip install -e .
```

### `No instances found`
```bash
python scripts/generate_instances.py --dl-size 9
```

### `No module named pytest`
```bash
pip install -e ".[dev]"
```

---

## 7. Directory Structure

```
negotiationbench/
├── negotiationbench/    core package
│   ├── core/            CS* computation, protocol, instance generation
│   ├── agents/          ECB, UCB-Expand, Ack-Weighted, RL, LLM agents
│   ├── domains/         6 negotiation domains + opponent library
│   └── eval/            metrics (CSDR, AR, SW), runner, leaderboard
├── scripts/
│   ├── generate_instances.py
│   ├── run_eval.py
│   └── compute_leaderboard.py
├── tests/
├── data/                generated data (excluded from git)
├── pyproject.toml
├── LICENSE
├── README.md
└── QUICKSTART.md
```

---

## 8. Deactivate / Reactivate

```bash
deactivate

cd /path/to/negotiationbench
source .venv/bin/activate
```
