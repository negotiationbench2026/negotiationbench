"""
Opponent modeling for negotiation agents.

Implements frequency-based opponent modeling that tracks the distribution
of bid values proposed by the opponent, used by the BOA-style agent to
estimate opponent preferences and set acceptance thresholds.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from negotiationbench.core.utility_space import BidResult


# ------------------------------------------------------------------
# Frequency-based opponent model
# ------------------------------------------------------------------

@dataclass
class IssueFrequencyModel:
    """Tracks how often the opponent proposes each value for one issue."""
    issue_id: int
    counts: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    total: int = 0

    def update(self, value: int) -> None:
        self.counts[value] += 1
        self.total += 1

    def frequency(self, value: int) -> float:
        if self.total == 0:
            return 0.0
        return self.counts[value] / self.total

    def most_frequent(self) -> Optional[int]:
        if not self.counts:
            return None
        return max(self.counts, key=lambda v: self.counts[v])


class FrequencyOpponentModel:
    """
    Frequency-based opponent model.

    Tracks the empirical distribution of bid values proposed by the
    opponent for each issue. Estimates opponent utility by checking
    how often proposed bids satisfy constraint regions.

    Args:
        num_issues: Number of negotiation issues.
    """

    def __init__(self, num_issues: int) -> None:
        self.num_issues = num_issues
        self._issue_models: Dict[int, IssueFrequencyModel] = {
            i: IssueFrequencyModel(issue_id=i) for i in range(num_issues)
        }
        self._bid_history: List[BidResult] = []
        self._utility_history: List[float] = []

    def update(self, bid: BidResult, utility_for_opponent: float) -> None:
        """Record a bid from the opponent.

        Args:
            bid: The opponent's proposed bid.
            utility_for_opponent: Estimated utility this bid gives the opponent.
        """
        self._bid_history.append(bid)
        self._utility_history.append(utility_for_opponent)

        for idx, issue_id in enumerate(bid.issues):
            if issue_id < self.num_issues:
                # Use midpoint of region as representative value
                region = bid.regions[idx] if idx < len(bid.regions) else [0, 0]
                mid_value = int((float(region[0]) + float(region[1])) / 2)
                self._issue_models[issue_id].update(mid_value)

    def estimate_opponent_concession_rate(self) -> float:
        """Estimate how quickly the opponent is conceding.

        Returns:
            Positive value = opponent is conceding (decreasing utility offers).
            Negative value = opponent is escalating.
            0.0 = insufficient history or stable.
        """
        if len(self._utility_history) < 3:
            return 0.0

        recent = self._utility_history[-3:]
        diffs = [recent[i+1] - recent[i] for i in range(len(recent)-1)]
        return sum(diffs) / len(diffs)

    def get_issue_model(self, issue_id: int) -> IssueFrequencyModel:
        return self._issue_models.get(issue_id, IssueFrequencyModel(issue_id))

    @property
    def num_bids_seen(self) -> int:
        return len(self._bid_history)

    @property
    def last_bid(self) -> Optional[BidResult]:
        return self._bid_history[-1] if self._bid_history else None

    @property
    def average_utility_offered(self) -> float:
        if not self._utility_history:
            return 0.0
        return sum(self._utility_history) / len(self._utility_history)
