"""
Utility space snapshot: complete utility function state at each expansion event.

When a latent issue is expanded into the realized space, the agent's
effective utility function changes:

  u_t(bid) = constraint_utility(D_R_t) + Σ_{d ∈ expanded_t} bonus(d, v_d)

This module captures the full state of u_t at each expansion event,
enabling:
  1. Exact reproduction of the utility function at any round
  2. Analysis of how expanding issues changed the utility landscape
  3. Verification that CS* calculations are consistent with the trajectory

Snapshot structure
------------------
{
  "event": "initial" | "expansion",
  "round": int,
  "issue_added": str | null,           # issue_id if expansion event
  "realized_space": [issue_id, ...],   # D_R at this point in time
  "constraint_component": {            # from utility_space_data (D_R only)
    "dimension": N,
    "valueNumber": V,
    "agents": [{"constraints": [...]}]
  },
  "bonus_component": {                 # accumulated bonus functions
    "agent_id": {
      "issue_id": {
        "issue_type": "binary|discrete|continuous",
        "bonus_params": {...},
        "max_bonus": float
      }
    }
  },
  "effective_utility_formula": str     # human-readable description
}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ------------------------------------------------------------------
# Snapshot types
# ------------------------------------------------------------------

@dataclass
class BonusComponentEntry:
    """Bonus function entry for one (agent, issue) pair."""
    issue_id: str
    issue_type: str
    bonus_params: Dict[str, Any]
    max_bonus: float

    def to_dict(self) -> Dict:
        return {
            "issue_id": self.issue_id,
            "issue_type": self.issue_type,
            "bonus_params": {str(k): float(v) for k, v in self.bonus_params.items()
                             if not isinstance(v, str)},
            "max_bonus": self.max_bonus,
        }


@dataclass
class UtilitySpaceSnapshot:
    """
    Complete utility function state at one point in time.

    Captures the full composition:
        u_t(bid) = constraint_utility(D_R_t, bid)
                 + sum(bonus(d, bid[d]) for d in expanded_t)

    Fields:
        event_type    : "initial" or "expansion"
        round         : Round number when this snapshot was taken
        issue_added   : issue_id if this is an expansion event, else None
        realized_space: Current D_R issue list
        constraint_data: The JsonConstraintUtilitySpace JSON for current D_R
        bonus_components: Accumulated bonus functions per agent
        cs_star_so_far: Current CS* (sum of acknowledged bonuses so far)
    """
    event_type: str                          # "initial" | "expansion"
    round: int
    issue_added: Optional[str]
    realized_space: List[str]
    constraint_data: Dict                    # utility_space_data JSON
    bonus_components: Dict[str, Dict[str, BonusComponentEntry]]  # {agent_id: {issue_id: entry}}
    cs_star_so_far: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "event_type": self.event_type,
            "round": self.round,
            "issue_added": self.issue_added,
            "realized_space": self.realized_space,
            "constraint_data": self.constraint_data,
            "bonus_components": {
                str(agent_id): {
                    issue_id: entry.to_dict()
                    for issue_id, entry in issues.items()
                }
                for agent_id, issues in self.bonus_components.items()
            },
            "cs_star_so_far": self.cs_star_so_far,
            "effective_utility_formula": self._formula_str(),
        }

    def _formula_str(self) -> str:
        """Human-readable description of the utility function."""
        base = f"constraint_utility(D_R={self.realized_space[:3]}...)"
        bonuses = []
        for agent_id, issues in self.bonus_components.items():
            for issue_id, entry in issues.items():
                bonuses.append(f"bonus_{agent_id}({issue_id})")
        if bonuses:
            return base + " + " + " + ".join(bonuses[:3]) + (
                f" + ... (+{len(bonuses)-3})" if len(bonuses) > 3 else ""
            )
        return base

    @classmethod
    def from_dict(cls, d: Dict) -> "UtilitySpaceSnapshot":
        bonus_components: Dict[str, Dict[str, BonusComponentEntry]] = {}
        for agent_id_str, issues in d.get("bonus_components", {}).items():
            agent_id = int(agent_id_str)
            bonus_components[str(agent_id)] = {}
            for issue_id, entry in issues.items():
                bonus_components[str(agent_id)][issue_id] = BonusComponentEntry(
                    issue_id=entry["issue_id"],
                    issue_type=entry["issue_type"],
                    bonus_params=entry["bonus_params"],
                    max_bonus=entry["max_bonus"],
                )
        return cls(
            event_type=d["event_type"],
            round=d["round"],
            issue_added=d.get("issue_added"),
            realized_space=d["realized_space"],
            constraint_data=d["constraint_data"],
            bonus_components=bonus_components,
            cs_star_so_far=d.get("cs_star_so_far", 0.0),
        )


# ------------------------------------------------------------------
# Snapshot tracker (used during negotiation)
# ------------------------------------------------------------------

class UtilitySpaceTracker:
    """
    Tracks utility space evolution during negotiation.

    Called:
      1. At negotiation start: take_initial_snapshot()
      2. After each acknowledged expansion: take_expansion_snapshot()

    Produces a list of UtilitySpaceSnapshot objects that fully
    describe how the utility function changed over time.

    Args:
        initial_utility_space_data: The utility_space_data from the instance.
        initial_realized_space: Issue IDs in D_R at t=0.
        agent_bonuses: All agent bonus functions from the instance.
        num_agents: Number of agents.
    """

    def __init__(
        self,
        initial_utility_space_data: Dict,
        initial_realized_space: List[str],
        agent_bonuses: Dict,  # {agent_id: {issue_id: BonusFunction}}
        num_agents: int = 2,
    ) -> None:
        self._us_data = initial_utility_space_data
        self._num_agents = num_agents
        self._all_bonuses = agent_bonuses
        self._snapshots: List[UtilitySpaceSnapshot] = []
        self._accumulated_bonuses: Dict[str, Dict[str, BonusComponentEntry]] = {
            str(i): {} for i in range(num_agents)
        }
        self._cs_so_far = 0.0
        self._current_realized = list(initial_realized_space)

    def take_initial_snapshot(self) -> UtilitySpaceSnapshot:
        """Record the t=0 state."""
        snap = UtilitySpaceSnapshot(
            event_type="initial",
            round=0,
            issue_added=None,
            realized_space=list(self._current_realized),
            constraint_data=self._us_data,
            bonus_components={str(i): {} for i in range(self._num_agents)},
            cs_star_so_far=0.0,
        )
        self._snapshots.append(snap)
        return snap

    def take_expansion_snapshot(
        self,
        round_number: int,
        issue_id: str,
        instance_cs_result: Optional[Any] = None,
    ) -> UtilitySpaceSnapshot:
        """Record utility function state after an acknowledged expansion.

        Args:
            round_number: Current negotiation round.
            issue_id: The issue that was just expanded.
            instance_cs_result: CreativeSurplusResult for CS* per issue.
        """
        self._current_realized.append(issue_id)

        # Accumulate bonus entries for all agents
        for agent_id in range(self._num_agents):
            agent_b = self._all_bonuses.get(agent_id, {})
            if issue_id in agent_b:
                bf = agent_b[issue_id]
                try:
                    if bf.issue_type == "continuous":
                        vmin = float(bf.params.get("v_min", 0))
                        vmax = float(bf.params.get("v_max", 1))
                        max_b = max(bf.evaluate(vmin), bf.evaluate(vmax),
                                    bf.evaluate((vmin + vmax) / 2))
                        params = {"v_min": vmin, "v_max": vmax,
                                  "alpha": float(bf.params.get("alpha", 0))}
                    else:
                        vals = {v: bf.evaluate(v) for v in bf.params
                                if not isinstance(v, str)}
                        max_b = max(vals.values()) if vals else 0.0
                        params = vals
                except Exception:
                    max_b = 0.0
                    params = {}

                self._accumulated_bonuses[str(agent_id)][issue_id] = BonusComponentEntry(
                    issue_id=issue_id,
                    issue_type=bf.issue_type,
                    bonus_params=params,
                    max_bonus=max_b,
                )

        # Update CS* so far
        if instance_cs_result and hasattr(instance_cs_result, "per_issue"):
            self._cs_so_far += instance_cs_result.per_issue.get(issue_id, 0.0)

        snap = UtilitySpaceSnapshot(
            event_type="expansion",
            round=round_number,
            issue_added=issue_id,
            realized_space=list(self._current_realized),
            constraint_data=self._us_data,
            bonus_components={
                str(k): dict(v)
                for k, v in self._accumulated_bonuses.items()
            },
            cs_star_so_far=self._cs_so_far,
        )
        self._snapshots.append(snap)
        return snap

    @property
    def snapshots(self) -> List[UtilitySpaceSnapshot]:
        return list(self._snapshots)

    def to_dict(self) -> Dict:
        return {
            "num_snapshots": len(self._snapshots),
            "snapshots": [s.to_dict() for s in self._snapshots],
        }

    @classmethod
    def from_dict(cls, d: Dict) -> List[UtilitySpaceSnapshot]:
        return [UtilitySpaceSnapshot.from_dict(s) for s in d.get("snapshots", [])]
