"""
Negotiation protocol: turn management and simulation loop.

Implements the sequential alternating-offers protocol used in
ANAC-style multi-agent negotiation, refactored for NegotiationBench.

Translated and refactored from the original src.zip engine (SetTurn.py,
mainallsaop.py).
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Sequence, Tuple

from negotiationbench.agents.agent import AbstractAgent


# ------------------------------------------------------------------
# Data types
# ------------------------------------------------------------------

class TerminationReason(Enum):
    AGREEMENT = auto()
    TIMEOUT = auto()
    OPT_OUT = auto()


@dataclass
class Outcome:
    """Result of a negotiation session."""
    reason: TerminationReason
    agreement_bid: Optional[Dict] = None
    rounds_taken: int = 0
    agreeing_agent_id: Optional[int] = None


@dataclass
class NegotiationLog:
    """Full log of a negotiation session."""
    outcome: Outcome
    round_logs: List[Dict] = field(default_factory=list)


# ------------------------------------------------------------------
# Turn ordering
# ------------------------------------------------------------------

class TurnScheduler:
    """Manages the turn order for a set of agents.

    Supports fixed sequential order and random permutation order.

    Args:
        num_agents: Number of agents.
        order: 'sequential' (fixed) or 'random' (shuffled each round).
    """

    def __init__(self, num_agents: int, order: str = "sequential") -> None:
        self.num_agents = num_agents
        self.order = order

    def get_turn_order(self) -> List[int]:
        """Return the agent order for one round."""
        order = list(range(self.num_agents))
        if self.order == "random":
            random.shuffle(order)
        return order


# ------------------------------------------------------------------
# Protocol engine
# ------------------------------------------------------------------

class NegotiationProtocol:
    """
    Sequential alternating-offers negotiation protocol.

    In each round, agents take turns in a fixed sequential order.
    On their turn, each agent:
      1. Proposes a bid (send_action).
      2. The opponent evaluates the bid (receive_action).
      3. If the opponent accepts, negotiation ends with agreement.

    Args:
        agents: List of agents in agent_id order.
        max_rounds: Maximum number of rounds before timeout.
        turn_order: 'sequential' or 'random'.
    """

    def __init__(
        self,
        agents: List[AbstractAgent],
        max_rounds: int = 100,
        turn_order: str = "sequential",
    ) -> None:
        self.agents = agents
        self.num_agents = len(agents)
        self.max_rounds = max_rounds
        self._scheduler = TurnScheduler(self.num_agents, turn_order)

    def run(self) -> NegotiationLog:
        """Execute the full negotiation and return the outcome log.

        Returns:
            NegotiationLog containing the outcome and per-round records.
        """
        log = NegotiationLog(
            outcome=Outcome(reason=TerminationReason.TIMEOUT, rounds_taken=self.max_rounds)
        )

        for round_num in range(1, self.max_rounds + 1):
            turn_order = self._scheduler.get_turn_order()
            round_record: Dict = {"round": round_num, "turns": []}

            for acting_agent_id in turn_order:
                acting_agent = self.agents[acting_agent_id]

                # Acting agent proposes
                bid = acting_agent.send_action()

                turn_record = {
                    "acting_agent": acting_agent_id,
                    "bid": bid,
                    "responses": {},
                }

                # All other agents evaluate the bid
                agreement_reached = False
                for evaluating_id, evaluating_agent in enumerate(self.agents):
                    if evaluating_id == acting_agent_id:
                        continue

                    utility = self._extract_utility(bid, acting_agent_id, evaluating_id)
                    accept, _ = evaluating_agent.receive_action(
                        utility=utility,
                        current_round=round_num,
                        max_rounds=self.max_rounds,
                    )
                    turn_record["responses"][evaluating_id] = {
                        "utility": utility,
                        "accept": accept,
                    }

                    if accept:
                        agreement_reached = True

                round_record["turns"].append(turn_record)

                if agreement_reached:
                    log.outcome = Outcome(
                        reason=TerminationReason.AGREEMENT,
                        agreement_bid=bid,
                        rounds_taken=round_num,
                        agreeing_agent_id=acting_agent_id,
                    )
                    log.round_logs.append(round_record)
                    return log

            log.round_logs.append(round_record)

        # Timeout
        log.outcome = Outcome(
            reason=TerminationReason.TIMEOUT,
            rounds_taken=self.max_rounds,
        )
        return log

    @staticmethod
    def _extract_utility(
        bid: Dict,
        sender_id: int,
        receiver_id: int,
    ) -> float:
        """Extract the utility value from a bid dict for the receiver."""
        # bid structure: {sender_id: {utility: float, issue: [...], region: [...]}}
        sender_info = bid.get(sender_id, {})
        return float(sender_info.get("utility", 0.0))
