"""
Nonlinear utility space engine.

Implements multi-start local search for bid generation and
bid evaluation (acceptance check) for constraint-based nonlinear
utility spaces, as used in ANAC 2013+ negotiation tournaments.

Translated and refactored from the original src.zip engine.
"""

from __future__ import annotations

import copy
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ------------------------------------------------------------------
# Data types
# ------------------------------------------------------------------

Bid = Dict[str, Any]  # issue_id -> value

@dataclass
class BidResult:
    """Result returned by bid generation or evaluation."""
    agent_id: int
    utility: float
    issues: List[int]          # list of issue IDs in the bid
    regions: List[List[float]] # [min, max] range for each issue


# ------------------------------------------------------------------
# Utility evaluation engine
# ------------------------------------------------------------------

class UtilitySpace:
    """
    Constraint-based nonlinear utility space for a single agent.

    Reads the domain/dimension from UtilitySpace.xml and evaluates
    utility using the constraint dictionary built by ConstraintDict.

    Args:
        agent_id: This agent's integer ID (0-indexed).
        num_agents: Total number of negotiating agents.
        constraint_info: Constraint dict for all agents, keyed by agent_id.
                         Each value maps constraint_id -> {utility, issue, region}.
        utility_space_xml: Path to UtilitySpace.xml.
    """

    def __init__(
        self,
        agent_id: int,
        num_agents: int,
        constraint_info: Dict[int, Dict],
        utility_space_xml: Path,
    ) -> None:
        self.agent_id = agent_id
        self.num_agents = num_agents
        self.constraint_info = constraint_info

        tree = ET.parse(utility_space_xml)
        self.domain_size: int = int(tree.find("Domain").text)   # type: ignore[union-attr]
        self.num_issues: int = int(tree.find("Dimension").text) # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Bid generation: multi-start local search
    # ------------------------------------------------------------------

    def get_bid_above_threshold(self, threshold: float = 0.0) -> BidResult:
        """Generate a bid with utility ≥ threshold via multi-start local search.

        Args:
            threshold: Minimum required utility (0.0 = accept any).

        Returns:
            BidResult with the best bid found.
        """
        best: Optional[BidResult] = None

        for _ in range(10):  # 10 random restarts
            status = self._random_status()
            result = self._evaluate(status)
            if best is None or result.utility > best.utility:
                best = result
            if best.utility >= threshold:
                break

        assert best is not None
        return best

    # ------------------------------------------------------------------
    # Bid evaluation: compute utility for a received bid
    # ------------------------------------------------------------------

    def evaluate_received_bid(
        self,
        sender_id: int,
        sender_bid: Dict[int, BidResult],
    ) -> BidResult:
        """Evaluate a bid proposed by another agent from this agent's perspective.

        Args:
            sender_id: Agent ID of the bidder.
            sender_bid: Dict mapping agent_id -> BidResult from the sender.

        Returns:
            BidResult representing this agent's utility for the received bid.
        """
        sender_result = sender_bid[sender_id]
        return self._evaluate_for_received(
            issues=sender_result.issues,
            regions=sender_result.regions,
        )

    # ------------------------------------------------------------------
    # Private: core evaluation
    # ------------------------------------------------------------------

    def _random_status(self) -> List[int]:
        """Generate a random assignment of values to issues."""
        return [random.randint(0, self.domain_size) for _ in range(self.num_issues)]

    def _evaluate(self, status: List[int]) -> BidResult:
        """Compute utility for a given status (value assignment)."""
        agent_constraints = self.constraint_info.get(self.agent_id, {})
        total_utility = 0.0
        satisfied_issues: set = set()
        all_issues: List[int] = []
        all_regions: List[List[float]] = []

        num_constraints = max(agent_constraints.keys(), default=-1) + 1

        for constraint_id in range(num_constraints):
            constraint = agent_constraints.get(constraint_id)
            if constraint is None:
                continue

            utility_val = float(constraint.get("utility", 0.0))
            issue_list: List[int] = constraint.get("issue", [])
            region_list: List[List[float]] = constraint.get("region", [])

            if self._constraint_satisfied(status, issue_list, region_list):
                total_utility += utility_val
                for issue in issue_list:
                    satisfied_issues.add(issue)
                all_issues.extend(issue_list)
                all_regions.extend(region_list)

        return BidResult(
            agent_id=self.agent_id,
            utility=total_utility,
            issues=all_issues,
            regions=all_regions,
        )

    def _evaluate_for_received(
        self,
        issues: List[int],
        regions: List[List[float]],
    ) -> BidResult:
        """Evaluate utility when we know the bid's issue/region structure."""
        agent_constraints = self.constraint_info.get(self.agent_id, {})
        total_utility = 0.0
        matched_issues: List[int] = []
        matched_regions: List[List[float]] = []

        num_constraints = max(agent_constraints.keys(), default=-1) + 1

        for constraint_id in range(num_constraints):
            constraint = agent_constraints.get(constraint_id)
            if constraint is None:
                continue

            utility_val = float(constraint.get("utility", 0.0))
            req_issues: List[int] = constraint.get("issue", [])
            req_regions: List[List[float]] = constraint.get("region", [])

            if self._bid_covers_constraint(issues, regions, req_issues, req_regions):
                total_utility += utility_val
                matched_issues.extend(req_issues)
                matched_regions.extend(req_regions)

        return BidResult(
            agent_id=self.agent_id,
            utility=total_utility,
            issues=matched_issues,
            regions=matched_regions,
        )

    @staticmethod
    def _constraint_satisfied(
        status: List[int],
        issue_list: List[int],
        region_list: List[List[float]],
    ) -> bool:
        """Check whether a status satisfies a constraint (all issues in range)."""
        for idx, issue_id in enumerate(issue_list):
            if issue_id >= len(status):
                return False
            value = status[issue_id]
            lo = float(region_list[idx][0])
            hi = float(region_list[idx][1])
            if not (lo <= value <= hi):
                return False
        return True

    @staticmethod
    def _bid_covers_constraint(
        bid_issues: List[int],
        bid_regions: List[List[float]],
        req_issues: List[int],
        req_regions: List[List[float]],
    ) -> bool:
        """Check whether a received bid satisfies a required constraint."""
        for idx, req_issue in enumerate(req_issues):
            if req_issue not in bid_issues:
                return False
            bid_idx = bid_issues.index(req_issue)
            lo = float(req_regions[idx][0])
            hi = float(req_regions[idx][1])
            bid_lo = float(bid_regions[bid_idx][0])
            bid_hi = float(bid_regions[bid_idx][1])
            # Check overlap
            if bid_lo > hi or bid_hi < lo:
                return False
        return True
