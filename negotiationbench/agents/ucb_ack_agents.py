"""
UCB-Expand and Ack-Weighted expansion agents.

UCB-Expand: treats each latent issue as a bandit arm.
Ack-Weighted: estimates ack probability and selects by expected net value.
"""
import math, random
from typing import Dict, Optional
from negotiationbench.core.action import Action, Accept, Propose, Expand
from negotiationbench.agents.ecb_agent import ECBAgent


class UCBExpandAgent(ECBAgent):
    """
    UCB-based expansion agent.

    Each latent issue d is treated as a bandit arm.
    After each round the reward is observed:
      r(d) = bonus_A(d, v*) - c(d) - lambda   if acknowledged
      r(d) = -c(d) - lambda                    if rejected

    The arm with highest UCB score is selected for expansion.
    lambda is a round-penalty to capture D_R negotiation opportunity cost.
    """

    def __init__(self, *args,
                 ucb_c: float = 1.0,
                 round_penalty: float = 0.05,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self._ucb_c = ucb_c
        self._lambda = round_penalty
        # per-issue stats
        self._ucb_counts: Dict[str, int] = {}
        self._ucb_means:  Dict[str, float] = {}
        self._pending_issue: Optional[str] = None  # last proposed issue

    def _ucb_score(self, issue_id: str, t: int) -> float:
        n = self._ucb_counts.get(issue_id, 0)
        mu = self._ucb_means.get(issue_id, 0.0)
        if n == 0:
            return float('inf')  # try everything once
        return mu + self._ucb_c * math.sqrt(math.log(t + 1) / n)

    def _consider_expansion(self, state, time_remaining):
        # Expand at most once every 2 rounds to preserve bidding turns
        if state.current_round % 2 != 1:
            return None
        remaining = [i for i in self._bonus_params._table
                     if i not in self._expanded_issues]
        if not remaining:
            return None
        t = state.current_round
        best = max(remaining, key=lambda d: self._ucb_score(d, t))
        self._pending_issue = best
        return Expand(issue_id=best)

    def receive_action(self, action, state):
        super().receive_action(action, state)
        # Update UCB stats after expansion response
        if self._pending_issue and hasattr(action, 'issue_id'):
            d = self._pending_issue
            acknowledged = getattr(action, '__class__', None).__name__ == 'AcknowledgeExpansion'
            max_b = self._bonus_params.max_bonus(d)
            c = 0.05  # normalized expansion cost proxy
            r = (max_b - c - self._lambda) if acknowledged else (-c - self._lambda)
            n = self._ucb_counts.get(d, 0)
            mu = self._ucb_means.get(d, 0.0)
            self._ucb_counts[d] = n + 1
            self._ucb_means[d] = (mu * n + r) / (n + 1)
            self._pending_issue = None


class AckWeightedAgent(ECBAgent):
    """
    Opponent-aware expansion agent.

    Selects issues by expected net value:
      score(d) = p_ack(d) * V_A(d) - c(d)

    p_ack(d) is updated online from observed ack/reject history.
    Initial estimate uses cost/bonus ratio (T10-style prior).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ack_counts:  Dict[str, int] = {}  # successes
        self._try_counts:  Dict[str, int] = {}  # attempts
        self._pending_issue: Optional[str] = None

    def _p_ack(self, issue_id: str) -> float:
        """Online Beta posterior mean with uniform prior."""
        a = self._ack_counts.get(issue_id, 1)   # prior alpha=1
        b = self._try_counts.get(issue_id, 1) - self._ack_counts.get(issue_id, 0) + 1
        return a / (a + b)

    def _consider_expansion(self, state, time_remaining):
        # Expand at most once every 2 rounds to preserve bidding turns
        if state.current_round % 2 != 1:
            return None
        remaining = [i for i in self._bonus_params._table
                     if i not in self._expanded_issues]
        if not remaining:
            return None

        def score(d):
            p = self._p_ack(d)
            v = self._bonus_params.max_bonus(d)
            c = 0.05
            return p * v - c

        best = max(remaining, key=score)
        if score(best) > self._reservation * 0.3:
            self._pending_issue = best
            return Expand(issue_id=best)
        return None

    def receive_action(self, action, state):
        super().receive_action(action, state)
        if self._pending_issue and hasattr(action, 'issue_id'):
            d = self._pending_issue
            acknowledged = action.__class__.__name__ == 'AcknowledgeExpansion'
            self._try_counts[d] = self._try_counts.get(d, 0) + 1
            if acknowledged:
                self._ack_counts[d] = self._ack_counts.get(d, 0) + 1
            self._pending_issue = None
