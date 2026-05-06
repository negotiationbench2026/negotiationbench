"""
Domain-based utility space for NegotiationBench experiments.

Generates realistic utility functions from domain issue structures
without requiring XML constraint files.

Each agent gets a randomly weighted utility function over the realized
issues, making negotiation non-trivial (agents disagree on values).

Usage:
    from negotiationbench.core.domain_utility_space import DomainUtilitySpace

    us = DomainUtilitySpace(agent_id=0, issues=realized_issues, seed=42)
    bid = us.get_bid_above_threshold(threshold=0.5)
"""

from __future__ import annotations

import random
from typing import List, Optional

from negotiationbench.core.latent_space import Issue
from negotiationbench.core.utility_space import BidResult


class DomainUtilitySpace:
    """
    Utility space generated directly from domain issue structures.

    Each agent gets randomly weighted preferences over issues.
    Utility = weighted sum of per-issue satisfaction scores.

    This gives agents genuinely different utility functions, making
    negotiation non-trivial and requiring actual learning/concession.

    Args:
        agent_id: This agent's integer ID.
        issues: Realized issue list (D_R).
        seed: Random seed for reproducibility.
        min_utility: Minimum utility for bids (reservation-like floor).
    """

    def __init__(
        self,
        agent_id: int,
        issues: List[Issue],
        seed: int = 0,
        min_utility: float = 0.0,
    ) -> None:
        self.agent_id = agent_id
        self.num_issues = len(issues)
        self.domain_size = 10  # compatibility with UtilitySpace interface
        self._issues = issues
        self._min_utility = min_utility

        # Each agent gets different random weights (seed is agent-specific)
        rng = random.Random(seed * 100 + agent_id)

        # Per-issue weights (sum to 1)
        raw_weights = [rng.uniform(0.3, 1.0) for _ in issues]
        total = sum(raw_weights)
        self._weights = [w / total for w in raw_weights]

        # Per-issue preferred values (agent-specific)
        self._preferred_values = []
        for issue in issues:
            if issue.issue_type == "continuous":
                v_min, v_max = float(issue.values[0]), float(issue.values[-1])
                pref = rng.uniform(v_min, v_max)
            elif issue.issue_type == "discrete":
                pref = rng.choice(issue.values)
            elif issue.issue_type == "binary":
                pref = rng.choice([0, 1])
            else:
                pref = issue.values[0] if issue.values else 0
            self._preferred_values.append(pref)

        # Ideal point utility = 1.0 (when all issues match preferred values)

    def get_bid_above_threshold(self, threshold: float = 0.0) -> BidResult:
        """Generate a bid with utility >= threshold.

        Uses hill-climbing from the ideal point toward concession.
        """
        # Start from ideal point
        best_bid = self._make_bid(self._preferred_values)
        best_util = self._compute_utility(self._preferred_values)

        if best_util >= threshold:
            return best_bid

        # If ideal point is below threshold, sample broadly
        rng = random.Random()
        for _ in range(30):
            candidate_values = self._sample_values(rng, concession=0.5)
            util = self._compute_utility(candidate_values)
            if util >= threshold:
                return self._make_bid(candidate_values)

        # Return best found
        return best_bid

    def get_bid_at_utility(self, target_utility: float) -> BidResult:
        """Generate a bid close to target_utility via concession."""
        rng = random.Random()
        best_bid = self._make_bid(self._preferred_values)
        best_diff = abs(self._compute_utility(self._preferred_values) - target_utility)

        for concession in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            for _ in range(10):
                values = self._sample_values(rng, concession=concession)
                util = self._compute_utility(values)
                diff = abs(util - target_utility)
                if diff < best_diff:
                    best_diff = diff
                    best_bid = self._make_bid(values)

        return best_bid

    def evaluate(self, values: list) -> float:
        """Compute utility for a given value assignment."""
        return self._compute_utility(values)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_utility(self, values: list) -> float:
        """Compute utility as weighted sum of per-issue scores."""
        total = 0.0
        for i, (issue, pref, weight) in enumerate(
            zip(self._issues, self._preferred_values, self._weights)
        ):
            value = values[i] if i < len(values) else pref
            score = self._issue_score(issue, value, pref)
            total += weight * score
        return total

    @staticmethod
    def _issue_score(issue: Issue, value, preferred) -> float:
        """Score for one issue: 1.0 at preferred, 0.0 at worst."""
        if issue.issue_type == "continuous":
            v_min = float(issue.values[0])
            v_max = float(issue.values[-1])
            if v_max == v_min:
                return 1.0
            # Distance-based score
            dist = abs(float(value) - float(preferred))
            max_dist = v_max - v_min
            return max(1.0 - dist / max_dist, 0.0)

        elif issue.issue_type in ("discrete", "binary"):
            return 1.0 if value == preferred else 0.0

        return 0.0

    def _sample_values(self, rng: random.Random, concession: float = 0.0) -> list:
        """Sample a value assignment with given concession level."""
        values = []
        for i, issue in enumerate(self._issues):
            pref = self._preferred_values[i]

            if issue.issue_type == "continuous":
                v_min = float(issue.values[0])
                v_max = float(issue.values[-1])
                # Blend preferred with random as concession increases
                random_val = rng.uniform(v_min, v_max)
                val = (1 - concession) * float(pref) + concession * random_val
                values.append(val)

            elif issue.issue_type in ("discrete", "binary"):
                if rng.random() < concession:
                    # Concede: pick a random value
                    values.append(rng.choice(issue.values))
                else:
                    values.append(pref)

            else:
                values.append(pref)

        return values

    def _make_bid(self, values: list) -> BidResult:
        """Convert value list to BidResult."""
        utility = self._compute_utility(values)
        issues = list(range(len(self._issues)))
        regions = []
        for i, (issue, val) in enumerate(zip(self._issues, values)):
            if issue.issue_type == "continuous":
                regions.append([float(val), float(val)])
            else:
                regions.append([val, val])

        return BidResult(
            agent_id=self.agent_id,
            utility=utility,
            issues=issues,
            regions=regions,
        )
