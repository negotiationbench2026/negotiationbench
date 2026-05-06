"""
NegotiationBench leaderboard generator.

Aggregates MetricsResult objects into a ranked leaderboard table
and exports to CSV and JSON.

Usage:
    from negotiationbench.eval.leaderboard import Leaderboard

    lb = Leaderboard(results)
    lb.print_table()
    lb.save_csv("leaderboard.csv")
    lb.save_json("leaderboard.json")
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from negotiationbench.eval.metrics import MetricsResult
from negotiationbench.eval.runner import RunResult, aggregate_by_agent


# ------------------------------------------------------------------
# Leaderboard row
# ------------------------------------------------------------------

@dataclass
class LeaderboardRow:
    """One row in the leaderboard (one agent, averaged across instances)."""
    rank: int
    agent_name: str
    score: float        # composite score [0,1]
    csdr: float         # Creative Surplus Discovery Rate
    ar: float           # Agreement Rate
    sw: float           # Social Welfare (mean)
    esr: Optional[float]  # Expansion Success Rate (None if never expanded)
    ee: Optional[float]   # Expansion Efficiency
    tfe: float          # Time to First Expansion (mean)
    n_runs: int         # number of evaluation runs


# ------------------------------------------------------------------
# Leaderboard
# ------------------------------------------------------------------

class Leaderboard:
    """
    Builds and exports the NegotiationBench leaderboard.

    Args:
        run_results: List of RunResult objects from EvaluationRunner.
    """

    def __init__(self, run_results: List[RunResult]) -> None:
        self._results = run_results
        self._rows: List[LeaderboardRow] = self._build()

    def _build(self) -> List[LeaderboardRow]:
        """Build ranked leaderboard rows from run results."""
        aggregated = aggregate_by_agent(self._results)

        rows: List[LeaderboardRow] = []
        for agent_name, stats in aggregated.items():
            esr_val = stats.get("esr", 0.0)
            ee_val = stats.get("ee", 0.0)
            rows.append(LeaderboardRow(
                rank=0,  # filled after sorting
                agent_name=agent_name,
                score=round(stats.get("score", 0.0), 4),
                csdr=round(stats.get("csdr", 0.0), 4),
                ar=round(stats.get("ar", 0.0), 4),
                sw=round(stats.get("sw", 0.0), 4),
                esr=round(esr_val, 4) if esr_val else None,
                ee=round(ee_val, 4) if ee_val else None,
                tfe=round(stats.get("tfe", 0.0), 1),
                n_runs=int(stats.get("n", 0)),
            ))

        # Sort by composite score descending
        rows.sort(key=lambda r: r.score, reverse=True)
        for i, row in enumerate(rows, start=1):
            row.rank = i

        return rows

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def print_table(self) -> None:
        """Print a formatted leaderboard table to stdout."""
        header = (
            f"{'Rank':>4}  {'Agent':<28}  "
            f"{'Score':>6}  {'CSDR':>6}  {'AR':>5}  "
            f"{'SW':>7}  {'ESR':>6}  {'EE':>6}  {'TFE':>5}  {'N':>4}"
        )
        sep = "─" * len(header)
        print(sep)
        print("NegotiationBench Leaderboard")
        print(sep)
        print(header)
        print(sep)

        for row in self._rows:
            esr_str = f"{row.esr:.4f}" if row.esr is not None else "  N/A"
            ee_str  = f"{row.ee:.4f}" if row.ee is not None else "  N/A"
            print(
                f"{row.rank:>4}  {row.agent_name:<28}  "
                f"{row.score:>6.4f}  {row.csdr:>6.4f}  {row.ar:>5.3f}  "
                f"{row.sw:>7.2f}  {esr_str:>6}  {ee_str:>6}  "
                f"{row.tfe:>5.1f}  {row.n_runs:>4}"
            )

        print(sep)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def save_csv(self, path: Path) -> None:
        """Save leaderboard to CSV."""
        path = Path(path)
        fieldnames = [
            "rank", "agent_name", "score", "csdr", "ar",
            "sw", "esr", "ee", "tfe", "n_runs",
        ]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self._rows:
                writer.writerow({
                    "rank": row.rank,
                    "agent_name": row.agent_name,
                    "score": row.score,
                    "csdr": row.csdr,
                    "ar": row.ar,
                    "sw": row.sw,
                    "esr": row.esr if row.esr is not None else "",
                    "ee": row.ee if row.ee is not None else "",
                    "tfe": row.tfe,
                    "n_runs": row.n_runs,
                })

    def save_json(self, path: Path) -> None:
        """Save full leaderboard to JSON."""
        path = Path(path)
        data = [
            {
                "rank": row.rank,
                "agent_name": row.agent_name,
                "score": row.score,
                "csdr": row.csdr,
                "ar": row.ar,
                "sw": row.sw,
                "esr": row.esr,
                "ee": row.ee,
                "tfe": row.tfe,
                "n_runs": row.n_runs,
            }
            for row in self._rows
        ]
        path.write_text(json.dumps({"leaderboard": data}, indent=2))

    def save_all_metrics_json(
        self,
        path: Path,
        run_results: Optional[List[RunResult]] = None,
    ) -> None:
        """Save all per-run MetricsResult objects to JSON (for analysis)."""
        results = run_results or self._results
        records = []
        for r in results:
            if r.success and r.metrics:
                m = r.metrics
                records.append({
                    "agent_name": m.agent_name,
                    "instance_id": m.instance_id,
                    "domain": m.domain,
                    "cs_level": m.cs_level,
                    "seed": m.seed,
                    "csdr": m.csdr,
                    "csm": m.csm,
                    "esr": m.esr,
                    "ee": m.ee,
                    "tfe": m.tfe,
                    "ar": m.ar,
                    "sw": m.sw,
                    "nw": m.nw,
                    "score": m.score,
                    "cs_star": m.cs_star,
                    "realized_cs": m.realized_cs,
                    "n_expand_proposed": m.n_expand_proposed,
                    "n_expand_acked": m.n_expand_acked,
                    "total_expansion_cost": m.total_expansion_cost,
                    "rounds_taken": m.rounds_taken,
                    "termination_reason": m.termination_reason,
                })
        Path(path).write_text(json.dumps({"runs": records}, indent=2))

    def save_run_logs(
        self,
        path: Path,
        run_results: Optional[List[RunResult]] = None,
    ) -> None:
        """Save full turn-by-turn run logs to JSON.

        Contains the complete negotiation trajectory for each run:
          - All actions (Propose, Accept, Expand, End)
          - Expansion events with bonus snapshots
          - Utility space state after each expansion
          - Termination info

        This enables full post-hoc analysis and exact reproduction.
        """
        results = run_results or self._results
        logs = []
        for r in results:
            if r.success and r.run_log is not None:
                logs.append({
                    "agent_name": r.agent_name,
                    "instance_id": r.instance_id,
                    "turns": r.run_log,
                })
        Path(path).write_text(json.dumps({"run_logs": logs}, indent=2))

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def rows(self) -> List[LeaderboardRow]:
        return self._rows

    def top_agent(self) -> Optional[str]:
        return self._rows[0].agent_name if self._rows else None
