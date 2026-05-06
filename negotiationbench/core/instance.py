"""
NegotiationInstance: the atomic unit of NegotiationBench evaluation.

Each instance defines:
  - Realized issues D_R (initial biddable space)
  - Latent issues D_L (with expansion costs)
  - Per-agent bonus functions (known at t=0 under Option A)
  - Ground-truth CS* and SW* metadata (oracle only)

Instance JSON format:
{
  "instance_id": "startup_acq_medium_seed42",
  "domain": "startup_acquisition",
  "cs_level": "medium",
  "seed": 42,
  "realized_issues": [...],
  "latent_issues": [...],
  "agent_bonuses": {agent_id: {issue_id: BonusFunction.params}},
  "metadata": {
    "sw_star_realized": 142.3,
    "cs_star": 56.4,
    "sw_star_full": 198.7,
    "cs_ratio": 0.396,
    "per_issue_cs": {"d1": 20.0, "d2": 36.4},
    "optimal_values": {"d1": 1, "d2": 0.3}
  }
}
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from negotiationbench.core.latent_space import Issue
from negotiationbench.core.surplus import BonusFunction, CreativeSurplusResult


# ------------------------------------------------------------------
# NegotiationInstance
# ------------------------------------------------------------------

@dataclass
class NegotiationInstance:
    """Complete specification of one NegotiationBench negotiation instance."""

    instance_id: str
    domain: str
    cs_level: str                     # "low", "medium", "high"
    seed: int
    num_agents: int

    # Issue spaces
    realized_issues: List[Issue]
    latent_issues: List[Issue]

    # Per-agent bonus functions {agent_id: {issue_id: BonusFunction}}
    # Known to each agent for their own issue (Option A)
    agent_bonuses: Dict[int, Dict[str, BonusFunction]]

    # Oracle metadata (stored at generation; NOT exposed to agents)
    cs_result: Optional[CreativeSurplusResult] = None

    # Utility space data for D_R (stored for full reproducibility)
    # {agent_id: JSON-compatible dict from generate_utility_space_json()}
    utility_space_data: Optional[Dict] = None

    # Utility space configuration (experimental variable)
    # Controls density and gradient shape of utility functions
    # density: "dense" (many constraints) or "sparse" (few constraints)
    # generation_type: 0=random, 1=one_hill, 2=two_hills, 3=several_hills
    utility_space_config: Optional[Dict] = None  # {"density": "dense", "generation_type": 1}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def realized_issue_ids(self) -> List[str]:
        return [iss.issue_id for iss in self.realized_issues]

    @property
    def latent_issue_ids(self) -> List[str]:
        return [iss.issue_id for iss in self.latent_issues]

    @property
    def cs_star(self) -> float:
        return self.cs_result.cs_star if self.cs_result else 0.0

    @property
    def sw_star_realized(self) -> float:
        return self.cs_result.sw_star_realized if self.cs_result else 0.0

    @property
    def cs_ratio(self) -> float:
        return self.cs_result.cs_ratio if self.cs_result else 0.0

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict:
        """Serialize the full instance to a JSON-compatible dict."""

        def issue_to_dict(iss: Issue) -> Dict:
            return {
                "id": iss.issue_id,
                "type": iss.issue_type,
                "values": iss.values,
                "expansion_cost": iss.expansion_cost,
            }

        def bf_to_dict(bf: BonusFunction) -> Dict:
            return {"type": bf.issue_type, "params": bf.params}

        agent_bonuses_serial: Dict = {
            str(agent_id): {
                issue_id: bf_to_dict(bf)
                for issue_id, bf in bonuses.items()
            }
            for agent_id, bonuses in self.agent_bonuses.items()
        }

        metadata: Dict = {}
        if self.cs_result is not None:
            metadata = {
                "sw_star_realized": self.cs_result.sw_star_realized,
                "cs_star": self.cs_result.cs_star,
                "sw_star_full": self.cs_result.sw_star_full,
                "cs_ratio": self.cs_result.cs_ratio,
                "per_issue_cs": self.cs_result.per_issue,
                "optimal_values": self.cs_result.optimal_values,
            }

        return {
            "instance_id": self.instance_id,
            "domain": self.domain,
            "cs_level": self.cs_level,
            "seed": self.seed,
            "num_agents": self.num_agents,
            "realized_issues": [issue_to_dict(i) for i in self.realized_issues],
            "latent_issues": [issue_to_dict(i) for i in self.latent_issues],
            "agent_bonuses": agent_bonuses_serial,
            "metadata": metadata,
            "utility_space_data": self.utility_space_data or {},
            "utility_space_config": self.utility_space_config or {},
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "NegotiationInstance":
        """Load an instance from a JSON file."""
        data = json.loads(path.read_text())
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict) -> "NegotiationInstance":
        def dict_to_issue(d: Dict) -> Issue:
            return Issue(
                issue_id=d["id"],
                issue_type=d["type"],
                values=d["values"],
                expansion_cost=d.get("expansion_cost", 0.0),
            )

        def dict_to_bf(issue_id: str, d: Dict) -> BonusFunction:
            return BonusFunction(
                issue_id=issue_id,
                issue_type=d["type"],
                params=d["params"],
            )

        realized = [dict_to_issue(i) for i in data["realized_issues"]]
        latent = [dict_to_issue(i) for i in data["latent_issues"]]

        agent_bonuses: Dict[int, Dict[str, BonusFunction]] = {}
        for agent_id_str, bonuses in data.get("agent_bonuses", {}).items():
            agent_id = int(agent_id_str)
            agent_bonuses[agent_id] = {
                issue_id: dict_to_bf(issue_id, bf_data)
                for issue_id, bf_data in bonuses.items()
            }

        # Reconstruct CS result if metadata present
        cs_result: Optional[CreativeSurplusResult] = None
        meta = data.get("metadata", {})
        if meta:
            cs_result = CreativeSurplusResult(
                cs_star=meta.get("cs_star", 0.0),
                per_issue=meta.get("per_issue_cs", {}),
                optimal_values=meta.get("optimal_values", {}),
                sw_star_realized=meta.get("sw_star_realized", 0.0),
                sw_star_full=meta.get("sw_star_full", 0.0),
                cs_ratio=meta.get("cs_ratio", 0.0),
            )

        return cls(
            instance_id=data["instance_id"],
            domain=data["domain"],
            cs_level=data["cs_level"],
            seed=data["seed"],
            num_agents=data.get("num_agents", 2),
            realized_issues=realized,
            latent_issues=latent,
            agent_bonuses=agent_bonuses,
            cs_result=cs_result,
            utility_space_data=data.get("utility_space_data") or None,
            utility_space_config=data.get("utility_space_config") or None,
        )
