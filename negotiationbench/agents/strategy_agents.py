"""
Tier 1 strategy agents for NegotiationBench.

Implements the built-in baseline agents that operate in the fixed space
(never issue Expand actions). These establish floor performance under
the standard Fixed Space Assumption paradigm.

Agents implemented:
  - FrequencyBasedAgent: BOA-style with opponent frequency model
  - NashSeekingAgent: moves toward the Nash bargaining solution
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from negotiationbench.agents.agent import AbstractAgent, TimeDependentAgent
from negotiationbench.core.opponent_model import FrequencyOpponentModel
from negotiationbench.core.utility_space import BidResult, UtilitySpace


# ------------------------------------------------------------------
# Frequency-based agent (BOA-style)
# ------------------------------------------------------------------

class FrequencyBasedAgent(TimeDependentAgent):
    """
    BOA-style agent with frequency-based opponent modeling.

    Acceptance strategy: accept if the received bid's utility exceeds
    the agent's current target utility AND exceeds the estimated
    concession rate of the opponent (adapted from Baarslag et al.).

    Bidding strategy: generate bids that maximize own utility while
    being aware of the opponent's historical concession pattern.

    Args:
        agent_id: This agent's integer ID.
        num_agents: Total number of agents.
        threshold_list: Per-agent reservation values.
        utility_space: This agent's utility space.
        concession_beta: Controls concession speed (higher = faster).
    """

    def __init__(
        self,
        agent_id: int,
        num_agents: int,
        threshold_list: Dict[int, float],
        utility_space: UtilitySpace,
        concession_beta: float = 0.2,
    ) -> None:
        super().__init__(agent_id, num_agents, threshold_list, utility_space)
        self._opponent_model = FrequencyOpponentModel(utility_space.num_issues)
        self._concession_beta = concession_beta
        self._current_round = 0
        self._max_rounds = 100

    def get_concession_value(self, current_round: int, max_rounds: int) -> float:
        """Time-dependent threshold with opponent concession adjustment.

        Base: linear concession from 1.0 down to reservation value.
        Adjustment: if opponent concedes quickly, we can be tougher.
        """
        self._current_round = current_round
        self._max_rounds = max_rounds

        reservation = float(self._threshold_list.get(self.agent_id, 0.0))
        time_ratio = current_round / max(max_rounds, 1)

        # Base Boulware-style threshold
        base_threshold = 1.0 - (1.0 - reservation) * (time_ratio ** self._concession_beta)

        # Adjust based on opponent concession rate
        opp_rate = self._opponent_model.estimate_opponent_concession_rate()
        if opp_rate > 0:
            # Opponent is conceding → we can hold higher threshold
            adjustment = min(opp_rate * 0.1, 0.05)
            return min(base_threshold + adjustment, 1.0)

        return base_threshold

    def receive_action(
        self,
        utility: float,
        current_round: int,
        max_rounds: int,
    ) -> Tuple[int, Dict]:
        threshold = self.get_concession_value(current_round, max_rounds)
        accept = 1 if utility >= threshold else 0
        counter = self.send_action()
        return accept, counter

    def receive_bid(self, bid: BidResult, utility_for_me: float) -> None:
        """Record opponent bid in the frequency model."""
        self._opponent_model.update(bid, utility_for_me)

    def get_name(self) -> str:
        return "FrequencyBasedAgent"


# ------------------------------------------------------------------
# Nash-seeking agent
# ------------------------------------------------------------------

class NashSeekingAgent(AbstractAgent):
    """
    Nash bargaining solution seeking agent.

    Proposes bids that maximise the Nash product:
        N(a) = (u_self(a) - d_self) × (u_opp(a) - d_opp)

    where d_i are the disagreement utilities (reservation values).

    Since the opponent's utility is not directly observable, we use
    a frequency-model estimate of the opponent's acceptance threshold.

    Args:
        agent_id: This agent's integer ID.
        num_agents: Total number of agents.
        reservation_values: Per-agent reservation (disagreement) utility.
        utility_space: This agent's utility space.
        num_candidates: Number of random bids to evaluate per round.
    """

    def __init__(
        self,
        agent_id: int,
        num_agents: int,
        reservation_values: Dict[int, float],
        utility_space: UtilitySpace,
        num_candidates: int = 50,
    ) -> None:
        self.agent_id = agent_id
        self.num_agents = num_agents
        self._reservations = reservation_values
        self._utility_space = utility_space
        self._num_candidates = num_candidates
        self._opponent_model = FrequencyOpponentModel(utility_space.num_issues)
        self._best_nash_bid: Optional[BidResult] = None

    def receive_action(
        self,
        utility: float,
        current_round: int,
        max_rounds: int,
    ) -> Tuple[int, Dict]:
        """Accept if received utility exceeds own reservation value."""
        d_self = float(self._reservations.get(self.agent_id, 0.0))
        accept = 1 if utility > d_self else 0
        counter = self.send_action()
        return accept, counter

    def send_action(self) -> Dict:
        """Generate the bid that maximises the estimated Nash product."""
        best_bid = self._find_nash_bid()
        return {
            self.agent_id: {
                "utility": best_bid.utility,
                "issue": best_bid.issues,
                "region": best_bid.regions,
            }
        }

    def receive_bid(self, bid: BidResult, utility_for_me: float) -> None:
        """Record opponent bid in the frequency model."""
        self._opponent_model.update(bid, utility_for_me)

    def get_name(self) -> str:
        return "NashSeekingAgent"

    def _find_nash_bid(self) -> BidResult:
        """Sample candidates and pick the one with highest Nash product."""
        d_self = float(self._reservations.get(self.agent_id, 0.0))
        d_opp = self._estimate_opp_reservation()

        best_bid: Optional[BidResult] = None
        best_nash: float = -1.0

        for _ in range(self._num_candidates):
            bid = self._utility_space.get_bid_above_threshold(threshold=d_self)
            u_self = bid.utility - d_self
            # Estimate opponent utility: use average offered utility as proxy
            u_opp_est = max(
                self._opponent_model.average_utility_offered - d_opp,
                0.0,
            )
            nash_product = u_self * u_opp_est if u_opp_est > 0 else u_self
            if nash_product > best_nash:
                best_nash = nash_product
                best_bid = bid

        # Fallback if no bid found
        if best_bid is None:
            best_bid = self._utility_space.get_bid_above_threshold()

        return best_bid

    def _estimate_opp_reservation(self) -> float:
        """Estimate opponent's reservation value from bid history."""
        if self._opponent_model.num_bids_seen == 0:
            return 0.0
        # Assume opponent's lowest recent offer ≈ reservation
        return self._opponent_model.average_utility_offered * 0.5
