"""
Recompute leaderboard from saved all_metrics.json.

Useful for re-ranking without re-running experiments,
or for combining results from multiple runs.

Usage:
    python scripts/compute_leaderboard.py
    python scripts/compute_leaderboard.py --input data/results/all_metrics.json
    python scripts/compute_leaderboard.py --filter-cs medium
    python scripts/compute_leaderboard.py --filter-domain river_valley
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from negotiationbench.eval.metrics import MetricsResult
from negotiationbench.eval.leaderboard import Leaderboard
from negotiationbench.eval.runner import RunResult


def load_metrics(path: Path) -> list[RunResult]:
    """Load all_metrics.json and reconstruct RunResult list."""
    data = json.loads(path.read_text())
    results = []
    for rec in data.get("runs", []):
        m = MetricsResult(
            agent_name=rec["agent_name"],
            instance_id=rec["instance_id"],
            domain=rec["domain"],
            cs_level=rec["cs_level"],
            seed=rec["seed"],
            csdr=rec["csdr"],
            csm=rec["csm"],
            esr=rec.get("esr"),
            ee=rec.get("ee"),
            tfe=rec["tfe"],
            ar=rec["ar"],
            sw=rec["sw"],
            nw=rec["nw"],
            score=rec["score"],
            cs_star=rec["cs_star"],
            realized_cs=rec["realized_cs"],
            n_expand_proposed=rec["n_expand_proposed"],
            n_expand_acked=rec["n_expand_acked"],
            total_expansion_cost=rec["total_expansion_cost"],
            rounds_taken=rec["rounds_taken"],
            termination_reason=rec["termination_reason"],
        )
        results.append(RunResult(
            agent_name=m.agent_name,
            instance_id=m.instance_id,
            metrics=m,
            success=True,
        ))
    return results


def filter_results(
    results: list[RunResult],
    filter_cs: str | None,
    filter_domain: str | None,
    filter_agent: str | None,
) -> list[RunResult]:
    """Apply optional filters."""
    out = results
    if filter_cs:
        out = [r for r in out if r.metrics and r.metrics.cs_level == filter_cs]
    if filter_domain:
        out = [r for r in out if r.metrics and r.metrics.domain == filter_domain]
    if filter_agent:
        out = [r for r in out if r.agent_name == filter_agent]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute NegotiationBench leaderboard")
    parser.add_argument(
        "--input", type=Path, default=Path("data/results/all_metrics.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/results"),
    )
    parser.add_argument("--filter-cs", default=None,
                        help="Filter by CS level (low/medium/high)")
    parser.add_argument("--filter-domain", default=None,
                        help="Filter by domain name")
    parser.add_argument("--filter-agent", default=None,
                        help="Show only one agent")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"File not found: {args.input}")
        print("Run run_eval.py first.")
        sys.exit(1)

    results = load_metrics(args.input)
    print(f"Loaded {len(results)} run records from {args.input}")

    results = filter_results(
        results, args.filter_cs, args.filter_domain, args.filter_agent
    )
    print(f"After filtering: {len(results)} records")

    if not results:
        print("No records match the filters.")
        sys.exit(0)

    lb = Leaderboard(results)
    lb.print_table()

    suffix = ""
    if args.filter_cs:
        suffix += f"_{args.filter_cs}"
    if args.filter_domain:
        suffix += f"_{args.filter_domain}"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lb.save_csv(args.output_dir / f"leaderboard{suffix}.csv")
    lb.save_json(args.output_dir / f"leaderboard{suffix}.json")
    print(f"\nSaved to {args.output_dir}/leaderboard{suffix}.*")


if __name__ == "__main__":
    main()
