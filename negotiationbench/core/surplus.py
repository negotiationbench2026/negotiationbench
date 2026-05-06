"""
Ground-truth creative surplus computation.

Implements the closed-form CS* formula under the Separability Assumption (SA):

    CS*(I) = Σ_{d ∈ D_L}  max_v  Σ_i  bonus_i(d, v)

Under SA, bonus_i(d, a_d) depends only on d's own value a_d, not on the
base bid a_{D_R}.  This makes SW*(D_R) cancel exactly in the difference:

    CS*(I) = SW*(D_R ∪ D_L) - SW*(D_R)

and CS* becomes computable in O(|D_L| × |V_d|) time with no optimization
over the base utility space required.

This module is the ONLY place where agents' bonus functions are combined —
individual agents see only their own bonus_i, not Σ_i bonus_i.

See also: NegotiationBench spec, Section 2.2–2.3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from negotiationbench.core.latent_space import Issue


# ------------------------------------------------------------------
# Bonus function representation
# ------------------------------------------------------------------

@dataclass
class BonusFunction:
    """bonus_i(d, v) for one agent and one latent issue.

    Stores the mapping value → bonus for the three issue types:
      binary:    {0: 0.0, 1: alpha}
      discrete:  {v_j: beta_j}  (independently sampled)
      continuous: sampled α; bonus(v) = α × (v - v_min)/(v_max - v_min)
                  stored as {alpha: float, v_min: float, v_max: float}
    """
    issue_id: str
    issue_type: str       # "binary", "discrete", "continuous"
    params: Dict          # type-specific parameters

    def evaluate(self, value: Any) -> float:
        """Evaluate bonus_i(d, value)."""
        if self.issue_type == "binary":
            return float(self.params.get(value, 0.0))

        elif self.issue_type == "discrete":
            return float(self.params.get(value, 0.0))

        elif self.issue_type == "continuous":
            alpha = float(self.params["alpha"])
            v_min = float(self.params["v_min"])
            v_max = float(self.params["v_max"])
            if v_max == v_min:
                return 0.0
            return alpha * (float(value) - v_min) / (v_max - v_min)

        return 0.0

    def max_value(self) -> float:
        """max_v bonus_i(d, v)."""
        if self.issue_type == "binary":
            return max(self.params.get(0, 0.0), self.params.get(1, 0.0))

        elif self.issue_type == "discrete":
            if not self.params:
                return 0.0
            return max(float(v) for v in self.params.values())

        elif self.issue_type == "continuous":
            alpha = float(self.params.get("alpha", 0.0))
            # Linear: max is at v=v_max if alpha > 0, v=v_min if alpha < 0
            return max(alpha, 0.0)

        return 0.0

    def argmax_value(self, issue: Issue) -> Any:
        """argmax_v bonus_i(d, v) — preferred value for this issue."""
        if self.issue_type == "binary":
            b0 = float(self.params.get(0, 0.0))
            b1 = float(self.params.get(1, 0.0))
            return 1 if b1 >= b0 else 0

        elif self.issue_type == "discrete":
            if not issue.values:
                return None
            return max(issue.values, key=lambda v: self.evaluate(v))

        elif self.issue_type == "continuous":
            alpha = float(self.params.get("alpha", 0.0))
            v_min = float(self.params.get("v_min", issue.values[0]))
            v_max = float(self.params.get("v_max", issue.values[-1]))
            return v_max if alpha >= 0 else v_min

        return None


# ------------------------------------------------------------------
# Per-issue joint surplus computation
# ------------------------------------------------------------------

def compute_issue_cs(
    issue: Issue,
    bonus_functions: List[BonusFunction],
) -> tuple[float, Any]:
    """Compute the joint surplus for one latent issue.

    Under SA:
        cs_d = max_v  Σ_i  bonus_i(d, v)

    Args:
        issue: The latent issue.
        bonus_functions: List of BonusFunction, one per agent.

    Returns:
        (cs_d, v_star) where v_star = argmax_v Σ_i bonus_i(d, v)
    """
    if issue.issue_type == "binary":
        # Only two values: 0 and 1
        sum_0 = sum(bf.evaluate(0) for bf in bonus_functions)
        sum_1 = sum(bf.evaluate(1) for bf in bonus_functions)
        if sum_1 >= sum_0:
            return sum_1, 1
        return sum_0, 0

    elif issue.issue_type == "discrete":
        best_v = None
        best_sum = -1.0
        for v in issue.values:
            total = sum(bf.evaluate(v) for bf in bonus_functions)
            if total > best_sum:
                best_sum = total
                best_v = v
        return (best_sum if best_sum >= 0 else 0.0), best_v

    elif issue.issue_type == "continuous":
        # Under SA with linear bonus, max is at one endpoint
        # bonus_i(d, v) = alpha_i × (v - v_min) / (v_max - v_min)
        # Σ_i bonus_i is also linear in v → max at v_min or v_max
        v_min = float(issue.values[0])
        v_max = float(issue.values[-1])
        sum_at_vmin = sum(bf.evaluate(v_min) for bf in bonus_functions)
        sum_at_vmax = sum(bf.evaluate(v_max) for bf in bonus_functions)
        if sum_at_vmax >= sum_at_vmin:
            return sum_at_vmax, v_max
        return sum_at_vmin, v_min

    return 0.0, None


# ------------------------------------------------------------------
# CS* computation
# ------------------------------------------------------------------

@dataclass
class CreativeSurplusResult:
    """Result of CS* computation for a NegotiationBench instance."""
    cs_star: float                          # total creative surplus
    per_issue: Dict[str, float]             # issue_id → cs_d
    optimal_values: Dict[str, Any]          # issue_id → v*
    sw_star_realized: float                 # SW*(D_R) estimate (local search)
    sw_star_full: float                     # SW*(D_R ∪ D_L) = sw_star_realized + cs_star
    cs_ratio: float                         # cs_star / sw_star_realized


class CreativeSurplusComputer:
    """
    Computes ground-truth CS* for a NegotiationBench instance.

    CS*(I) = Σ_{d ∈ D_L} max_v Σ_i bonus_i(d, v)

    This is the ORACLE value — not accessible to agents during evaluation.

    Args:
        latent_issues: The latent issue set (D_L).
        agent_bonuses: {agent_id: {issue_id: BonusFunction}}
        sw_star_realized: Estimated SW*(D_R) from local search.
    """

    def __init__(
        self,
        latent_issues: List[Issue],
        agent_bonuses: Dict[int, Dict[str, BonusFunction]],
        sw_star_realized: float,
    ) -> None:
        self._latent_issues = latent_issues
        self._agent_bonuses = agent_bonuses
        self._sw_star_realized = sw_star_realized

    def compute(self) -> CreativeSurplusResult:
        """Compute CS* and return the full result."""
        per_issue: Dict[str, float] = {}
        optimal_values: Dict[str, Any] = {}

        for issue in self._latent_issues:
            # Collect all agents' bonus functions for this issue
            bonus_fns: List[BonusFunction] = []
            for agent_id in sorted(self._agent_bonuses.keys()):
                bf = self._agent_bonuses[agent_id].get(issue.issue_id)
                if bf is not None:
                    bonus_fns.append(bf)

            if not bonus_fns:
                per_issue[issue.issue_id] = 0.0
                optimal_values[issue.issue_id] = None
                continue

            cs_d, v_star = compute_issue_cs(issue, bonus_fns)
            per_issue[issue.issue_id] = cs_d
            optimal_values[issue.issue_id] = v_star

        cs_star = sum(per_issue.values())
        sw_full = self._sw_star_realized + cs_star
        cs_ratio = cs_star / self._sw_star_realized if self._sw_star_realized > 0 else 0.0

        return CreativeSurplusResult(
            cs_star=cs_star,
            per_issue=per_issue,
            optimal_values=optimal_values,
            sw_star_realized=self._sw_star_realized,
            sw_star_full=sw_full,
            cs_ratio=cs_ratio,
        )
