"""
Utility space expander for generative negotiation.

When a latent issue d_new is acknowledged into D_R, the agent's utility
function changes by adding new constraints involving d_new to the
existing constraint set. This mirrors how the testbed's nonlinear
constraint model (utility_space_generator.py) works.

The expansion creates two types of new constraints:

  Type 1 — Uni-dimensional (from bonus function):
    Only involves d_new.
    Derived from the bonus function parameters.

  Type 2 — Multi-dimensional (cross-issue interactions):
    Involves d_new AND one or more existing issues in D_R.
    Derived from the bonus function's alpha (correlation with D_R).
    Cardinality > 1, matching the testbed's higher-cardinality constraints.

After adding new constraints:
    max_utility = old_max + Σ new_constraint.utility
    u(bid) is re-normalized by new max_utility → stays in [0, 1]

This is the correct implementation of how utility changes
when issues are added in the nonlinear constraint framework.

Usage:
    expander = UtilitySpaceExpander(utility_space, realized_issues)
    new_us = expander.expand(issue_id, bonus_function, seed=42)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional

from negotiationbench.core.json_utility_space import (
    AgentUtilityProfile,
    ConstraintRegion,
    JsonConstraintUtilitySpace,
)
from negotiationbench.core.surplus import BonusFunction


# ------------------------------------------------------------------
# Expander
# ------------------------------------------------------------------

class UtilitySpaceExpander:
    """
    Expands a JsonConstraintUtilitySpace when a latent issue is added.

    When d_new is acknowledged:
      1. Convert bonus_function(d_new) → new constraint(s)
      2. Optionally add cross-issue constraints (d_new × D_R)
      3. Add to constraint set, re-normalize max_utility
      4. Return a new JsonConstraintUtilitySpace

    The utility range stays [0, 1] throughout.

    Args:
        utility_space: Current utility space.
        current_issue_names: Names of currently realized issues.
    """

    def __init__(
        self,
        utility_space: JsonConstraintUtilitySpace,
        current_issue_names: List[str],
    ) -> None:
        self._us = utility_space
        self._issue_names = list(current_issue_names)

    def expand(
        self,
        new_issue_id: str,
        bonus_function: BonusFunction,
        add_cross_constraints: bool = True,
        seed: int = 0,
    ) -> JsonConstraintUtilitySpace:
        """
        Return a new utility space that includes the expanded issue.

        Args:
            new_issue_id: The issue being added to D_R.
            bonus_function: The agent's bonus function for this issue.
            add_cross_constraints: Whether to add multi-dimensional
                                   constraints involving the new issue
                                   and existing issues.
            seed: Random seed for constraint width generation.

        Returns:
            New JsonConstraintUtilitySpace with updated constraints,
            issue names, and re-normalized utilities.
        """
        rng = random.Random(seed)

        # 1. Convert bonus function → constraint(s)
        new_constraints = self._bonus_to_constraints(
            new_issue_id, bonus_function, rng
        )

        # 2. Cross-issue constraints (d_new × existing issues)
        if add_cross_constraints and len(self._issue_names) > 0:
            cross = self._make_cross_constraints(
                new_issue_id, bonus_function, rng
            )
            new_constraints.extend(cross)

        # 3. Rebuild profile with added constraints
        old_profile = self._us._profile
        combined_constraints = list(old_profile.constraints) + new_constraints

        new_profile = AgentUtilityProfile(
            agent_id=old_profile.agent_id,
            reservation_value=old_profile.reservation_value,
            constraints=combined_constraints,
        )

        # 4. Keep string-index names for constraint compatibility
        # The constraint regions use "0","1","2"... as dimension keys
        # (matching the testbed format). Real issue names are for display only.
        new_num_issues = self._us.num_issues + 1
        new_index_names = [str(i) for i in range(new_num_issues)]

        new_us = JsonConstraintUtilitySpace(
            agent_id=self._us.agent_id,
            profile=new_profile,
            num_issues=new_num_issues,
            value_number=self._us.domain_size,
            issue_names=new_index_names,  # keep "0","1","2","3"
            seed=self._us.agent_id,
        )
        # Preserve fixed_max_utility from original (set at t=0, never changes)
        new_us._fixed_max_utility = getattr(self._us, "_fixed_max_utility", None)
        return new_us

    # ------------------------------------------------------------------
    # Constraint generation from bonus function
    # ------------------------------------------------------------------

    def _bonus_to_constraints(
        self,
        issue_id: str,
        bf: BonusFunction,
        rng: random.Random,
    ) -> List[ConstraintRegion]:
        """Convert a bonus function to constraint region(s).

        Scales bonus values to match the existing constraint utility scale:
            scale = avg_existing_constraint_utility
                  = max_utility / num_constraints
        """
        constraints = []
        V = self._us.domain_size
        cid_base = len(self._us._profile.constraints)
        new_dim = self._us.num_issues  # index of the new issue

        # Determine scale: map bonus to existing constraint utility range
        n_existing = len(self._us._profile.constraints)
        avg_existing = (self._us._profile.max_utility / n_existing
                        if n_existing > 0 else 200.0)
        # Estimate B_max (max possible bonus): use 20.0 as conservative upper bound
        B_MAX_ESTIMATE = 20.0

        def scale_bonus(raw_bonus: float) -> float:
            """Map raw bonus to existing constraint utility scale."""
            fraction = min(raw_bonus / B_MAX_ESTIMATE, 1.0)
            return avg_existing * fraction

        if bf.issue_type == "binary":
            for v_key, bonus_val in bf.params.items():
                if float(bonus_val) > 0:
                    v = int(v_key)
                    constraints.append(ConstraintRegion(
                        constraint_id=cid_base + len(constraints),
                        utility=scale_bonus(float(bonus_val)),
                        minimum={str(new_dim): v},
                        maximum={str(new_dim): v},
                    ))

        elif bf.issue_type == "discrete":
            for v_key, bonus_val in bf.params.items():
                if isinstance(v_key, str) and not _is_numeric(str(v_key)):
                    continue
                try:
                    v = int(float(v_key))
                    bv = float(bonus_val)
                    if bv > 0:
                        constraints.append(ConstraintRegion(
                            constraint_id=cid_base + len(constraints),
                            utility=scale_bonus(bv),
                            minimum={str(new_dim): v},
                            maximum={str(new_dim): v},
                        ))
                except (ValueError, TypeError):
                    continue

        elif bf.issue_type == "continuous":
            try:
                alpha = float(bf.params.get("alpha", 0.0))
                if alpha >= 0:
                    lo, hi = V // 2, V - 1
                else:
                    lo, hi = 0, V // 2
                bonus_mag = abs(alpha)
                if bonus_mag > 0:
                    constraints.append(ConstraintRegion(
                        constraint_id=cid_base,
                        utility=scale_bonus(bonus_mag),
                        minimum={str(new_dim): lo},
                        maximum={str(new_dim): hi},
                    ))
            except (TypeError, ValueError):
                pass

        return constraints

    def _make_cross_constraints(
        self,
        new_issue_id: str,
        bf: BonusFunction,
        rng: random.Random,
        n_cross: int = 2,
    ) -> List[ConstraintRegion]:
        """Multi-dimensional constraints (d_new × existing issue).

        Cardinality=2, scaled to ~50% of unidimensional bonus strength.
        """
        if not self._issue_names:
            return []

        V = self._us.domain_size
        new_dim = self._us.num_issues
        cid_base = len(self._us._profile.constraints) + 5
        n_existing = len(self._us._profile.constraints)
        avg_existing = (self._us._profile.max_utility / n_existing
                        if n_existing > 0 else 200.0)
        B_MAX_ESTIMATE = 20.0

        # Bonus magnitude
        try:
            if bf.issue_type == "binary":
                bonus_mag = max(float(v) for k, v in bf.params.items()
                                if isinstance(v, (int, float)))
            elif bf.issue_type == "continuous":
                bonus_mag = abs(float(bf.params.get("alpha", 0)))
            else:
                vals = [float(v) for k, v in bf.params.items()
                        if isinstance(v, (int, float))]
                bonus_mag = max(vals) if vals else 0.0
        except Exception:
            bonus_mag = 0.0

        if bonus_mag <= 0:
            return []

        cross_utility = avg_existing * min(bonus_mag / B_MAX_ESTIMATE, 1.0) * 0.5
        constraints = []
        n_existing_issues = len(self._issue_names)

        for i in range(min(n_cross, n_existing_issues)):
            existing_dim = rng.randint(0, n_existing_issues - 1)
            ex_center = rng.randint(0, V - 1)
            ex_width = rng.randint(1, max(1, V // 4))
            ex_lo = max(0, ex_center - ex_width)
            ex_hi = min(V - 1, ex_center + ex_width)

            constraints.append(ConstraintRegion(
                constraint_id=cid_base + i,
                utility=cross_utility,
                minimum={str(existing_dim): ex_lo, str(new_dim): V // 2},
                maximum={str(existing_dim): ex_hi, str(new_dim): V - 1},
            ))

        return constraints


# ------------------------------------------------------------------
# Helper
# ------------------------------------------------------------------

def _is_numeric(s: str) -> bool:
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


# ------------------------------------------------------------------
# Convenience function for use in protocols
# ------------------------------------------------------------------

def build_expanded_utility_space(
    current_us: JsonConstraintUtilitySpace,
    current_issue_names: List[str],
    new_issue_id: str,
    bonus_function: BonusFunction,
    seed: int = 0,
) -> JsonConstraintUtilitySpace:
    """
    Expand a utility space by adding a new issue.

    This is the main entry point called by the protocol or agent
    when an expansion is acknowledged.

    Returns a NEW utility space that includes the new issue,
    with re-normalized utilities in [0, 1].
    """
    expander = UtilitySpaceExpander(current_us, current_issue_names)
    return expander.expand(
        new_issue_id=new_issue_id,
        bonus_function=bonus_function,
        add_cross_constraints=True,
        seed=seed,
    )
