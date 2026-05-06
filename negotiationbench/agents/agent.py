"""
Base agent implementation for negotiation.

Provides a time-dependent concession agent (Boulware-style threshold)
that can be extended to implement more sophisticated strategies.

Translated and refactored from the original src.zip engine.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

from negotiationbench.core.utility_space import BidResult, UtilitySpace


# ------------------------------------------------------------------
# Abstract base
# ------------------------------------------------------------------

class AbstractAgent(ABC):
    """Abstract base class for all NegotiationBench agents."""

    @abstractmethod
    def receive_action(
        self,
        utility: float,
        current_round: int,
        max_rounds: int,
    ) -> Tuple[int, Dict]:
        """Process a received bid and return (accept_flag, counter_bid).

        Args:
            utility: Utility value of the received bid for this agent.
            current_round: Current negotiation round (1-indexed).
            max_rounds: Maximum number of rounds.

        Returns:
            (accept, counter_bid) where accept ∈ {0, 1}.
        """

    @abstractmethod
    def send_action(self) -> Dict:
        """Generate and return this agent's bid proposal."""

    @abstractmethod
    def get_name(self) -> str:
        """Return the agent's display name."""


# ------------------------------------------------------------------
# Time-dependent concession agent
# ------------------------------------------------------------------

class TimeDependentAgent(AbstractAgent):
    """
    A simple time-dependent concession agent.

    Accepts any offer whose utility exceeds a threshold that remains
    constant over time (can be subclassed to add concession curves).

    Args:
        agent_id: This agent's integer ID (0-indexed).
        num_agents: Total number of negotiating agents.
        threshold_list: Per-agent threshold values.
        utility_space: The agent's utility space engine.
    """

    def __init__(
        self,
        agent_id: int,
        num_agents: int,
        threshold_list: Dict[int, float],
        utility_space: UtilitySpace,
    ) -> None:
        self.agent_id = agent_id
        self.num_agents = num_agents
        self._threshold_list = threshold_list
        self._utility_space = utility_space
        self._last_received_bid: Optional[Dict] = None

    # ------------------------------------------------------------------
    # Concession value (override to implement Boulware / Conceder etc.)
    # ------------------------------------------------------------------

    def get_concession_value(self, current_round: int, max_rounds: int) -> float:
        """Return the acceptance threshold for this round.

        Default: constant threshold (no concession).
        Override with e.g. ``1.0 - (t/T)^beta`` for time-dependent curves.

        Args:
            current_round: Current round number.
            max_rounds: Total number of rounds.

        Returns:
            Threshold in [0, 1] — accept offers with utility >= this value.
        """
        return float(self._threshold_list.get(self.agent_id, 0.5))

    # ------------------------------------------------------------------
    # AbstractAgent implementation
    # ------------------------------------------------------------------

    def receive_action(
        self,
        utility: float,
        current_round: int,
        max_rounds: int,
    ) -> Tuple[int, Dict]:
        """Accept the bid if its utility exceeds the current threshold.

        Returns:
            (1, counter_bid_dict) if accepting, (0, counter_bid_dict) otherwise.
            counter_bid_dict contains this agent's evaluation of the received bid.
        """
        threshold = self.get_concession_value(current_round, max_rounds)
        accept = 1 if utility >= threshold else 0

        # Generate a counter-bid regardless (used for logging)
        counter_bid = self.send_action()
        return accept, counter_bid

    def send_action(self) -> Dict:
        """Generate a bid above the current concession threshold."""
        bid_result: BidResult = self._utility_space.get_bid_above_threshold()
        return {
            self.agent_id: {
                "utility": bid_result.utility,
                "issue": bid_result.issues,
                "region": bid_result.regions,
            }
        }

    def get_name(self) -> str:
        return "TimeDependentAgent"


# ------------------------------------------------------------------
# Boulware variant
# ------------------------------------------------------------------

class BoulwareAgent(TimeDependentAgent):
    """Boulware agent: starts high, concedes sharply near the deadline."""

    def get_concession_value(self, current_round: int, max_rounds: int) -> float:
        base_threshold = float(self._threshold_list.get(self.agent_id, 0.5))
        time_ratio = current_round / max(max_rounds, 1)
        # Boulware: concedes very little until near the deadline
        return base_threshold * (1.0 - time_ratio ** 10)

    def get_name(self) -> str:
        return "BoulwareAgent"


# ------------------------------------------------------------------
# Conceder variant
# ------------------------------------------------------------------

class ConcederAgent(TimeDependentAgent):
    """Conceder agent: starts low, concedes quickly early on."""

    def get_concession_value(self, current_round: int, max_rounds: int) -> float:
        base_threshold = float(self._threshold_list.get(self.agent_id, 0.5))
        time_ratio = current_round / max(max_rounds, 1)
        # Conceder: concedes quickly
        return base_threshold * (1.0 - time_ratio ** 0.1)

    def get_name(self) -> str:
        return "ConcederAgent"
