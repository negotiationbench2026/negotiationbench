"""
NegotiationBench instance generator.

Generates NegotiationInstance objects with controlled CS* levels using
the B_max calibration formula:

    B_max = 2r × SW*(D_R) / (n × |D_L|)

where r is the target CS*/SW*(D_R) ratio (centre of the CS level range).

Sampling distributions (Section 9.1 of the spec):
  Binary issues:      bonus_i(d, 1) ~ Uniform[0, B_max], bonus_i(d, 0) = 0
  Continuous issues:  bonus_i(d, v) = α_i × (v-v_min)/(v_max-v_min),
                      α_i ~ Uniform[0, B_max]
  Discrete issues:    bonus_i(d, v_j) ~ Uniform[0, B_max] independently

Rejection sampling ensures the realized CS*/SW*(D_R) ratio falls within
the target range for the chosen CS level.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from negotiationbench.core.instance import NegotiationInstance
from negotiationbench.core.json_utility_space import generate_utility_space_json
from negotiationbench.core.latent_space import Issue
from negotiationbench.core.surplus import BonusFunction, CreativeSurplusComputer


# ------------------------------------------------------------------
# CS level configuration
# ------------------------------------------------------------------

def _scale_expansion_costs(
    latent_issues: list,
    b_max: float,
    beta_range: tuple = (0.3, 0.8),
) -> list:
    """
    Scale expansion costs to match bonus scale (B_max).

    expansion_cost(d) is set proportionally within [beta_min, beta_max] × B_max,
    preserving the relative ordering of original costs.

    This ensures T10's rational evaluation (bonus >= cost) is meaningful:
    with Uniform[0, B_max] bonuses, β = cost/B_max controls acceptance rate.
    """
    import copy
    if not latent_issues or b_max <= 0:
        return latent_issues

    orig_costs = [i.expansion_cost or 1.0 for i in latent_issues]
    c_min, c_max = min(orig_costs), max(orig_costs)
    beta_min, beta_max = beta_range

    scaled = []
    for issue, orig in zip(latent_issues, orig_costs):
        issue_copy = copy.copy(issue)
        if c_max > c_min:
            frac = (orig - c_min) / (c_max - c_min)
        else:
            frac = 0.5
        beta = beta_min + frac * (beta_max - beta_min)
        issue_copy.expansion_cost = beta * b_max
        scaled.append(issue_copy)
    return scaled


CS_LEVEL_CONFIGS = {
    "low":    {"range": (0.05, 0.15), "r": 0.10},
    "medium": {"range": (0.20, 0.40), "r": 0.30},
    "high":   {"range": (0.50, 1.00), "r": 0.75},
}


# ------------------------------------------------------------------
# Instance generator
# ------------------------------------------------------------------

class InstanceGenerator:
    """
    Generates NegotiationBench instances with controlled CS levels.

    Args:
        domain_name: Name of the negotiation domain.
        realized_issues: Initial realized issues (D_R).
        latent_issues: Latent issues (D_L).
        num_agents: Number of agents (default 2).
        sw_star_realized: SW*(D_R) estimate from local search.
        max_rejection_samples: Max rejection sampling iterations (default 20).
    """

    def __init__(
        self,
        domain_name: str,
        realized_issues: List[Issue],
        latent_issues: List[Issue],
        num_agents: int = 2,
        sw_star_realized: float = 100.0,
        max_rejection_samples: int = 20,
        generation_type: int = 1,
    ) -> None:
        self.domain_name = domain_name
        self.realized_issues = realized_issues
        self.latent_issues = latent_issues
        self.num_agents = num_agents
        self.sw_star_realized = sw_star_realized
        self.max_rejection_samples = max_rejection_samples
        self.generation_type = generation_type

    def generate(
        self,
        cs_level: str,
        seed: int,
    ) -> NegotiationInstance:
        """Generate one instance with the given CS level and seed.

        Uses rejection sampling to ensure CS*/SW*(D_R) falls within the
        target range for this CS level.

        Args:
            cs_level: "low", "medium", or "high".
            seed: Random seed for reproducibility.

        Returns:
            A fully populated NegotiationInstance with CS* metadata.

        Raises:
            ValueError if an unknown CS level is provided.
        """
        if cs_level not in CS_LEVEL_CONFIGS:
            raise ValueError(f"Unknown cs_level '{cs_level}'. Use: {list(CS_LEVEL_CONFIGS)}")

        cfg = CS_LEVEL_CONFIGS[cs_level]
        target_lo, target_hi = cfg["range"]
        r = cfg["r"]

        # B_max from the calibration formula
        n_latent = max(len(self.latent_issues), 1)
        b_max = 2 * r * self.sw_star_realized / (self.num_agents * n_latent)

        rng = random.Random(seed)

        for attempt in range(self.max_rejection_samples):
            agent_bonuses = self._sample_bonuses(b_max, rng)

            # Compute CS*
            computer = CreativeSurplusComputer(
                latent_issues=self.latent_issues,
                agent_bonuses=agent_bonuses,
                sw_star_realized=self.sw_star_realized,
            )
            cs_result = computer.compute()

            # Check if within target range
            ratio = cs_result.cs_ratio
            if target_lo <= ratio <= target_hi:
                scaled_latent = _scale_expansion_costs(self.latent_issues, b_max)
                instance_id = f"{self.domain_name}_{cs_level}_seed{seed}"
                return NegotiationInstance(
                    instance_id=instance_id,
                    domain=self.domain_name,
                    cs_level=cs_level,
                    seed=seed,
                    num_agents=self.num_agents,
                    realized_issues=list(self.realized_issues),
                    latent_issues=list(scaled_latent),
                    agent_bonuses=agent_bonuses,
                    cs_result=cs_result,
                    utility_space_data=generate_utility_space_json(
                        num_issues=len(self.realized_issues),
                        num_agents=self.num_agents,
                        value_number=10,
                        generation_type=self.generation_type,
                        seed=seed,
                    ),
                    utility_space_config={
                        "generation_type": self.generation_type,
                        "value_number": 10,
                        "num_issues": len(self.realized_issues),
                        "num_agents": self.num_agents,
                    },
                )

        # Fallback: return the last attempt even if out of range
        # (rare in practice; documented in spec as "≤5 resamples expected")
        agent_bonuses = self._sample_bonuses(b_max, rng)
        computer = CreativeSurplusComputer(
            latent_issues=self.latent_issues,
            agent_bonuses=agent_bonuses,
            sw_star_realized=self.sw_star_realized,
        )
        cs_result = computer.compute()
        scaled_latent = _scale_expansion_costs(self.latent_issues, b_max)
        instance_id = f"{self.domain_name}_{cs_level}_seed{seed}_fallback"
        return NegotiationInstance(
            instance_id=instance_id,
            domain=self.domain_name,
            cs_level=cs_level,
            seed=seed,
            num_agents=self.num_agents,
            realized_issues=list(self.realized_issues),
            latent_issues=list(scaled_latent),
            agent_bonuses=agent_bonuses,
            cs_result=cs_result,
            utility_space_data=generate_utility_space_json(
                num_issues=len(self.realized_issues),
                num_agents=self.num_agents,
                value_number=10,
                generation_type=self.generation_type,
                seed=seed,
            ),
            utility_space_config={
                "generation_type": self.generation_type,
                "value_number": 10,
                "num_issues": len(self.realized_issues),
                "num_agents": self.num_agents,
            },
        )

    # ------------------------------------------------------------------
    # Bonus sampling
    # ------------------------------------------------------------------

    def _sample_bonuses(
        self,
        b_max: float,
        rng: random.Random,
    ) -> Dict[int, Dict[str, BonusFunction]]:
        """Sample bonus functions for all agents and latent issues."""
        agent_bonuses: Dict[int, Dict[str, BonusFunction]] = {}
        for agent_id in range(self.num_agents):
            agent_bonuses[agent_id] = {}
            for issue in self.latent_issues:
                bf = self._sample_one_bonus(issue, b_max, rng)
                agent_bonuses[agent_id][issue.issue_id] = bf
        return agent_bonuses

    @staticmethod
    def _sample_one_bonus(
        issue: Issue,
        b_max: float,
        rng: random.Random,
    ) -> BonusFunction:
        """Sample bonus_i(d, ·) for one agent and one issue."""
        if issue.issue_type == "binary":
            alpha = rng.uniform(0.0, b_max)
            return BonusFunction(
                issue_id=issue.issue_id,
                issue_type="binary",
                params={0: 0.0, 1: alpha},
            )

        elif issue.issue_type == "continuous":
            v_min = float(issue.values[0])
            v_max = float(issue.values[-1])
            alpha = rng.uniform(0.0, b_max)
            return BonusFunction(
                issue_id=issue.issue_id,
                issue_type="continuous",
                params={"alpha": alpha, "v_min": v_min, "v_max": v_max},
            )

        elif issue.issue_type == "discrete":
            params = {v: rng.uniform(0.0, b_max) for v in issue.values}
            return BonusFunction(
                issue_id=issue.issue_id,
                issue_type="discrete",
                params=params,
            )

        # Fallback
        return BonusFunction(
            issue_id=issue.issue_id,
            issue_type=issue.issue_type,
            params={},
        )


# ------------------------------------------------------------------
# Batch generation (used by scripts/generate_instances.py)
# ------------------------------------------------------------------

def generate_instance_matrix(
    domain_name: str,
    realized_issues: List[Issue],
    latent_issues: List[Issue],
    num_agents: int = 2,
    sw_star_realized: float = 100.0,
    seeds: Optional[List[int]] = None,
    cs_levels: Optional[List[str]] = None,
) -> List[NegotiationInstance]:
    """Generate the full domain × CS level × seed matrix.

    Args:
        domain_name: Domain identifier.
        realized_issues: D_R.
        latent_issues: D_L.
        num_agents: Number of agents.
        sw_star_realized: SW*(D_R) estimate.
        seeds: List of random seeds (default: range(5)).
        cs_levels: List of CS levels (default: all three).

    Returns:
        List of NegotiationInstances, one per (cs_level, seed) pair.
    """
    if seeds is None:
        seeds = list(range(5))
    if cs_levels is None:
        cs_levels = ["low", "medium", "high"]

    generator = InstanceGenerator(
        domain_name=domain_name,
        realized_issues=realized_issues,
        latent_issues=latent_issues,
        num_agents=num_agents,
        sw_star_realized=sw_star_realized,
    )

    instances = []
    for cs_level in cs_levels:
        for seed in seeds:
            inst = generator.generate(cs_level=cs_level, seed=seed)
            instances.append(inst)

    return instances
