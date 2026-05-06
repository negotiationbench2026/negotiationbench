"""
NegotiationBench evaluation metrics.

Computes all metrics from a completed negotiation run log
and a NegotiationInstance (which contains ground-truth CS*).

Metrics
-------
Generative negotiation metrics (new):
  CSDR  Creative Surplus Discovery Rate = realized_cs / CS*        [0,1]
  CSM   Creative Surplus Magnitude      = realized_cs              absolute
  ESR   Expansion Success Rate          = n_ack / n_expand         [0,1] or N/A
  EE    Expansion Efficiency            = CSM / total_expand_cost  or N/A
  TFE   Time to First Expansion         = first expand round       int or T+1

Standard negotiation metrics:
  AR    Agreement Rate                  = 1 if agreement else 0
  SW    Social Welfare                  = Σ_i u_i(a*) at agreement
  NW    Nash Welfare                    = Π_i max(u_i - d_i, 0)

Leaderboard composite:
  Score = 0.4×CSDR + 0.3×SW_norm + 0.2×AR + 0.1×EE_norm
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from negotiationbench.core.action import TerminationReason
from negotiationbench.core.instance import NegotiationInstance
from negotiationbench.core.generative_protocol import TurnLog


# ------------------------------------------------------------------
# Run log summary (input to metrics)
# ------------------------------------------------------------------

@dataclass
class RunSummary:
    """Summary of one negotiation run, extracted from TurnLog list."""

    # Termination
    terminated: bool = False
    reason: Optional[TerminationReason] = None
    rounds_taken: int = 0

    # Agreement
    agreement: bool = False
    agreement_bid: Optional[Dict] = None

    # Expansion stats
    n_expand_proposed: int = 0    # Expand() issued
    n_expand_acked: int = 0       # AcknowledgeExpansion received
    n_expand_rejected: int = 0    # RejectExpansion received
    first_expand_round: Optional[int] = None
    acknowledged_issue_ids: List[str] = field(default_factory=list)
    total_expansion_cost: float = 0.0

    # Per-agent utilities at agreement
    agent_utilities: Dict[int, float] = field(default_factory=dict)

    @classmethod
    def from_turn_logs(
        cls,
        logs: List[TurnLog],
        max_rounds: int,
        expansion_costs: Optional[Dict[str, float]] = None,
    ) -> "RunSummary":
        """Build a RunSummary from the turn log produced by GenerativeNegotiationProtocol."""
        summary = cls(rounds_taken=max_rounds)
        expansion_costs = expansion_costs or {}

        for tlog in logs:
            # Termination
            if tlog.terminated:
                summary.terminated = True
                summary.reason = tlog.termination_reason
                summary.rounds_taken = tlog.round_number
                if tlog.termination_reason == TerminationReason.AGREEMENT:
                    summary.agreement = True
                    summary.agreement_bid = getattr(tlog.action, "bid", None)

            # Expansion tracking
            from negotiationbench.core.action import Expand, AcknowledgeExpansion, RejectExpansion
            if isinstance(tlog.action, Expand):
                summary.n_expand_proposed += 1
                if summary.first_expand_round is None:
                    summary.first_expand_round = tlog.round_number
                cost = expansion_costs.get(tlog.action.issue_id, 0.0)
                summary.total_expansion_cost += cost

            if tlog.expansion_response is not None:
                if isinstance(tlog.expansion_response, AcknowledgeExpansion):
                    summary.n_expand_acked += 1
                    if tlog.expansion_issue:
                        summary.acknowledged_issue_ids.append(tlog.expansion_issue)
                elif isinstance(tlog.expansion_response, RejectExpansion):
                    summary.n_expand_rejected += 1

        return summary


# ------------------------------------------------------------------
# Metrics result
# ------------------------------------------------------------------

@dataclass
class MetricsResult:
    """All metrics for one (agent, instance, run) triple."""

    # Identity
    agent_name: str = ""
    instance_id: str = ""
    domain: str = ""
    cs_level: str = ""
    seed: int = 0

    # Generative metrics
    csdr: float = 0.0           # Creative Surplus Discovery Rate [0,1]
    csm: float = 0.0            # Creative Surplus Magnitude
    esr: Optional[float] = None # Expansion Success Rate (None = N/A)
    ee: Optional[float] = None  # Expansion Efficiency (None = N/A)
    tfe: int = 0                # Time to First Expansion (T+1 if never)

    # Standard metrics
    ar: int = 0                 # Agreement Rate (0 or 1)
    sw: float = 0.0             # Social Welfare
    nw: float = 0.0             # Nash Welfare

    # Composite leaderboard score
    score: float = 0.0

    # Raw values for diagnostics
    cs_star: float = 0.0
    realized_cs: float = 0.0
    sw_star_full: float = 0.0
    n_expand_proposed: int = 0
    n_expand_acked: int = 0
    total_expansion_cost: float = 0.0
    rounds_taken: int = 0
    termination_reason: str = ""


# ------------------------------------------------------------------
# Metrics computer
# ------------------------------------------------------------------

class MetricsComputer:
    """
    Computes all NegotiationBench metrics for one run.

    Args:
        instance: The NegotiationInstance (contains CS* ground truth).
        summary: RunSummary extracted from the turn log.
        agent_name: Display name of the evaluated agent.
        reservation_values: Per-agent disagreement utilities {agent_id: float}.
        sw_norm_max: SW normalisation ceiling (default: sw_star_full).
        ee_norm_max: EE normalisation ceiling (default: set per-run).
    """

    def __init__(
        self,
        instance: NegotiationInstance,
        summary: RunSummary,
        agent_name: str,
        reservation_values: Optional[Dict[int, float]] = None,
        sw_norm_max: Optional[float] = None,
        ee_norm_max: Optional[float] = None,
    ) -> None:
        self._inst = instance
        self._summary = summary
        self._agent_name = agent_name
        self._reservations = reservation_values or {}
        self._sw_norm_max = sw_norm_max
        self._ee_norm_max = ee_norm_max

    def compute(self) -> MetricsResult:
        r = MetricsResult(
            agent_name=self._agent_name,
            instance_id=self._inst.instance_id,
            domain=self._inst.domain,
            cs_level=self._inst.cs_level,
            seed=self._inst.seed,
        )

        cs_star = self._inst.cs_star
        sw_star_full = self._inst.cs_result.sw_star_full if self._inst.cs_result else 0.0
        r.cs_star = cs_star
        r.sw_star_full = sw_star_full
        r.rounds_taken = self._summary.rounds_taken
        r.termination_reason = (
            self._summary.reason.name if self._summary.reason else "TIMEOUT"
        )

        # ── AR ───────────────────────────────────────────────────────
        r.ar = 1 if self._summary.agreement else 0

        # ── SW / NW ──────────────────────────────────────────────────
        if self._summary.agreement and self._summary.agent_utilities:
            utils = list(self._summary.agent_utilities.values())
            r.sw = sum(utils)
            r.nw = float(_product(
                max(u - self._reservations.get(i, 0.0), 0.0)
                for i, u in self._summary.agent_utilities.items()
            ))
        else:
            r.sw = 0.0
            r.nw = 0.0

        # ── realized CS ──────────────────────────────────────────────
        # CS = surplus from acknowledged expansions
        realized_cs = self._compute_realized_cs()
        r.csm = realized_cs
        r.realized_cs = realized_cs
        r.csdr = realized_cs / cs_star if cs_star > 0 else 0.0
        r.csdr = min(r.csdr, 1.0)  # clamp to [0,1]

        # ── ESR ──────────────────────────────────────────────────────
        if self._summary.n_expand_proposed > 0:
            r.esr = self._summary.n_expand_acked / self._summary.n_expand_proposed
        else:
            r.esr = None  # N/A: no expansion attempted

        # ── EE ───────────────────────────────────────────────────────
        if (self._summary.total_expansion_cost > 0 and realized_cs > 0):
            r.ee = realized_cs / self._summary.total_expansion_cost
        else:
            r.ee = None  # N/A

        # ── TFE ──────────────────────────────────────────────────────
        if self._summary.first_expand_round is not None:
            r.tfe = self._summary.first_expand_round
        else:
            r.tfe = self._summary.rounds_taken + 1  # never expanded

        r.n_expand_proposed = self._summary.n_expand_proposed
        r.n_expand_acked = self._summary.n_expand_acked
        r.total_expansion_cost = self._summary.total_expansion_cost

        # ── Composite score ───────────────────────────────────────────
        r.score = self._composite_score(r, sw_star_full)

        return r

    def _compute_realized_cs(self) -> float:
        """Sum CS* contributions from issues present in the final agreement.

        Creative surplus is only "realized" if:
        1. The issue was acknowledged (entered D_R), AND
        2. The negotiation reached final agreement (AR=1)

        If no agreement was reached, realized_cs = 0 regardless of
        how many issues were expanded.
        """
        if not self._inst.cs_result:
            return 0.0
        # No agreement → no creative surplus realized
        if not self._summary.agreement:
            return 0.0
        total = 0.0
        for issue_id in self._summary.acknowledged_issue_ids:
            total += self._inst.cs_result.per_issue.get(issue_id, 0.0)
        return total

    def _composite_score(self, r: MetricsResult, sw_star_full: float) -> float:
        """Compute leaderboard composite score.

        Score = 0.4×CSDR + 0.3×SW_norm + 0.2×AR + 0.1×EE_norm
        """
        # SW normalisation
        sw_ceiling = self._sw_norm_max or sw_star_full
        sw_norm = min(r.sw, sw_ceiling) / sw_ceiling if sw_ceiling > 0 else 0.0

        # EE normalisation (EE_max = 1/min_cost heuristic, or provided)
        ee_norm = 0.0
        if r.ee is not None:
            ee_max = self._ee_norm_max or max(r.ee, 1.0)
            ee_norm = min(r.ee / ee_max, 1.0) if ee_max > 0 else 0.0

        return (
            0.4 * r.csdr
            + 0.3 * sw_norm
            + 0.2 * float(r.ar)
            + 0.1 * ee_norm
        )


# ------------------------------------------------------------------
# Utility helpers
# ------------------------------------------------------------------

def _product(iterable) -> float:
    result = 1.0
    for x in iterable:
        result *= x
    return result
