"""
NegotiationBench opponent library.

Defines T1–T10 opponent types used in the paper's experiments.

T1  Fixed-threshold     : always bids max utility; accepts iff u ≥ fixed threshold
T2  Boulware            : time-dependent concession (slow)
T3  Conceder            : time-dependent concession (fast)
T4  Frequency-based     : BOA-style with opponent frequency model
T5  Nash-seeking        : moves toward Nash bargaining solution
T6  Expansion-friendly  : always AcknowledgeExpansion  ← ESR analysis key
T7  Expansion-hostile   : always RejectExpansion        ← ESR analysis key
T8  Myopic              : maximises single-round utility; no long-term planning
T9  Adaptive BOA        : not implemented; noted as future work
T10 Rational            : accepts expansion iff expected_bonus ≥ c(d)  (pseudo-LLM)

Usage:
    from negotiationbench.domains.opponent_library import OpponentLibrary

    opponent = OpponentLibrary.create("T6", agent_id=1, instance=inst)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from negotiationbench.core.action import (
    Accept, Action, AcknowledgeExpansion, End, Expand,
    ExpansionResponse, NegotiationOutcome, Propose, RejectExpansion,
)
from negotiationbench.core.generative_protocol import (
    AbstractGenerativeAgent, NegotiationState,
)
from negotiationbench.core.instance import NegotiationInstance
from negotiationbench.core.latent_space import ExpansionProposal, Issue
from negotiationbench.core.utility_space import BidResult


# ------------------------------------------------------------------
# Base opponent class
# ------------------------------------------------------------------

class BaseOpponent(AbstractGenerativeAgent):
    """Base class for all opponent types."""

    def __init__(self, agent_id: int, reservation: float = 0.3) -> None:
        self.agent_id = agent_id
        self.reservation = reservation
        self._last_received_utility: float = 0.0
        self._round: int = 0

    def receive_start(self, state: NegotiationState) -> None:
        self._round = 0

    def receive_action(self, action: Action, state: NegotiationState) -> None:
        if isinstance(action, Propose):
            for aid, info in action.bid.items():
                if aid != self.agent_id and isinstance(info, dict):
                    self._last_received_utility = float(info.get("utility", 0.0))

    def receive_end(self, outcome: NegotiationOutcome) -> None:
        pass

    def _make_bid(self, utility: float = 0.6) -> Dict:
        return {self.agent_id: {"utility": utility, "issue": [], "region": []}}


# ------------------------------------------------------------------
# T1: Fixed-threshold
# ------------------------------------------------------------------

class T1FixedThreshold(BaseOpponent):
    """Always proposes max utility bid; accepts iff u ≥ fixed threshold."""

    def __init__(self, agent_id: int, threshold: float = 0.7) -> None:
        super().__init__(agent_id, threshold)
        self.threshold = threshold

    def send_action(self, state: NegotiationState) -> Action:
        self._round += 1
        if self._last_received_utility >= self.threshold:
            return Accept()
        return Propose(bid=self._make_bid(utility=0.9))

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        return AcknowledgeExpansion(proposal.issue_id)

    def __repr__(self) -> str:
        return f"T1FixedThreshold(threshold={self.threshold})"


# ------------------------------------------------------------------
# T2: Boulware (wraps agent.py)
# ------------------------------------------------------------------

class T2Boulware(BaseOpponent):
    """Boulware time-dependent concession (slow conceder)."""

    def send_action(self, state: NegotiationState) -> Action:
        self._round += 1
        t, T = state.current_round, state.max_rounds
        threshold = 1.0 - (1.0 - self.reservation) * (t / max(T, 1)) ** 10
        if self._last_received_utility >= threshold:
            return Accept()
        target = max(threshold, self.reservation)
        return Propose(bid=self._make_bid(utility=target))

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        return AcknowledgeExpansion(proposal.issue_id)


# ------------------------------------------------------------------
# T3: Conceder (wraps agent.py)
# ------------------------------------------------------------------

class T3Conceder(BaseOpponent):
    """Conceder time-dependent concession (fast conceder)."""

    def send_action(self, state: NegotiationState) -> Action:
        self._round += 1
        t, T = state.current_round, state.max_rounds
        threshold = 1.0 - (1.0 - self.reservation) * (t / max(T, 1)) ** 0.1
        if self._last_received_utility >= threshold:
            return Accept()
        target = max(threshold, self.reservation)
        return Propose(bid=self._make_bid(utility=target))

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        return AcknowledgeExpansion(proposal.issue_id)


# ------------------------------------------------------------------
# T4: Frequency-based (wraps strategy_agents.py)
# ------------------------------------------------------------------

class T4FrequencyBased(BaseOpponent):
    """BOA-style agent with frequency-based opponent modeling."""

    def __init__(self, agent_id: int, reservation: float = 0.3) -> None:
        super().__init__(agent_id, reservation)
        self._offer_history = []

    def receive_action(self, action: Action, state: NegotiationState) -> None:
        super().receive_action(action, state)
        if isinstance(action, Propose):
            self._offer_history.append(self._last_received_utility)

    def send_action(self, state: NegotiationState) -> Action:
        self._round += 1
        t, T = state.current_round, state.max_rounds
        time_ratio = t / max(T, 1)
        threshold = 1.0 - (1.0 - self.reservation) * (time_ratio ** 0.2)

        # Frequency adjustment: if opponent concedes, hold threshold
        if len(self._offer_history) >= 3:
            recent = self._offer_history[-3:]
            rate = (recent[-1] - recent[0]) / 2
            if rate < 0:  # opponent conceding
                threshold = min(threshold + 0.03, 1.0)

        if self._last_received_utility >= threshold:
            return Accept()
        return Propose(bid=self._make_bid(utility=threshold))

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        return AcknowledgeExpansion(proposal.issue_id)


# ------------------------------------------------------------------
# T5: Nash-seeking (wraps strategy_agents.py)
# ------------------------------------------------------------------

class T5NashSeeking(BaseOpponent):
    """Accepts any offer above reservation; proposes at midpoint."""

    def send_action(self, state: NegotiationState) -> Action:
        self._round += 1
        if self._last_received_utility > self.reservation:
            return Accept()
        mid = (1.0 + self.reservation) / 2
        return Propose(bid=self._make_bid(utility=mid))

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        return AcknowledgeExpansion(proposal.issue_id)


# ------------------------------------------------------------------
# T6: Expansion-friendly ← key for ESR analysis
# ------------------------------------------------------------------

class T6ExpansionFriendly(BaseOpponent):
    """
    Always acknowledges expansion proposals.

    Models an agent that welcomes creative issue addition,
    e.g. because they expect any new issue to benefit them.

    Key in ESR analysis: ECB should achieve ESR ≈ 1.0 vs T6.
    """

    def send_action(self, state: NegotiationState) -> Action:
        self._round += 1
        t, T = state.current_round, state.max_rounds
        threshold = 1.0 - (1.0 - self.reservation) * (t / max(T, 1)) ** 5
        if self._last_received_utility >= threshold:
            return Accept()
        return Propose(bid=self._make_bid(utility=threshold))

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        """Always acknowledge — expansion-friendly behaviour."""
        return AcknowledgeExpansion(proposal.issue_id)

    def on_space_expanded(self, issue: Issue) -> None:
        pass  # happy to see new issues


# ------------------------------------------------------------------
# T7: Expansion-hostile ← key for ESR analysis
# ------------------------------------------------------------------

class T7ExpansionHostile(BaseOpponent):
    """
    Always rejects expansion proposals.

    Models an agent that is resistant to changing the negotiation scope,
    e.g. due to risk aversion or strategic manipulation.

    Key in ESR analysis: ECB should achieve ESR = 0.0 vs T7.
    CSDR should also be 0.0 since expansions never succeed.
    """

    def send_action(self, state: NegotiationState) -> Action:
        self._round += 1
        t, T = state.current_round, state.max_rounds
        threshold = 1.0 - (1.0 - self.reservation) * (t / max(T, 1)) ** 5
        if self._last_received_utility >= threshold:
            return Accept()
        return Propose(bid=self._make_bid(utility=threshold))

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        """Always reject — expansion-hostile behaviour."""
        return RejectExpansion(proposal.issue_id)


# ------------------------------------------------------------------
# T8: Myopic
# ------------------------------------------------------------------

class T8Myopic(BaseOpponent):
    """
    Maximises single-round utility with no long-term planning.

    Accepts any offer above reservation immediately; never strategically
    delays. No concession over time — just grab the best available now.
    """

    def send_action(self, state: NegotiationState) -> Action:
        self._round += 1
        if self._last_received_utility >= self.reservation:
            return Accept()
        return Propose(bid=self._make_bid(utility=0.95))

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        # Myopic: acknowledge if expansion seems immediately valuable
        return AcknowledgeExpansion(proposal.issue_id)


# ------------------------------------------------------------------
# T10: Rational (pseudo-LLM) ← main experiment opponent
# ------------------------------------------------------------------

class T10Rational(BaseOpponent):
    """
    Rational T10 opponent: pseudo-LLM expansion evaluator.

    Accepts expansions iff expected_bonus ≥ expansion_cost (rational).
    Uses BonusParams known at t=0 (Option A).

    Paper description:
        "T10 implements rational expansion evaluation using bonus estimates,
         capturing the decision structure of LLM-based agents under Option A."

    Args:
        bonus_params: This agent's bonus functions (Option A).
        cost_multiplier: Accept threshold multiplier (default 1.0).
    """

    def __init__(
        self,
        agent_id: int,
        bonus_params: "BonusParams",
        reservation: float = 0.3,
        cost_multiplier: float = 1.0,
    ) -> None:
        super().__init__(agent_id, reservation)
        self._bp = bonus_params
        self._cost_mult = cost_multiplier

    def send_action(self, state: NegotiationState) -> Action:
        self._round += 1
        t, T = state.current_round, state.max_rounds
        threshold = 1.0 - (1.0 - self.reservation) * (t / max(T, 1)) ** 5
        if self._last_received_utility >= threshold:
            return Accept()
        return Propose(bid=self._make_bid(utility=threshold))

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        """Rational evaluation: accept iff expected bonus ≥ cost."""
        from negotiationbench.agents.llm_generator import RationalT10Evaluator
        ev = RationalT10Evaluator(self._bp, self._cost_mult)
        # expansion_cost from proposal
        cost = proposal.cost_paid
        if ev.should_acknowledge(proposal.issue_id, cost):
            return AcknowledgeExpansion(proposal.issue_id)
        return RejectExpansion(proposal.issue_id)


# ------------------------------------------------------------------
# Opponent factory
# ------------------------------------------------------------------

# Import here to avoid circular imports
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from negotiationbench.agents.legacy_adapter import BonusParams


class OpponentLibrary:
    """Factory for creating opponent agents by type name."""

    TYPES = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T10"]

    @classmethod
    def create(
        cls,
        opponent_type: str,
        agent_id: int,
        instance: Optional[NegotiationInstance] = None,
        reservation: float = 0.3,
        **kwargs,
    ) -> AbstractGenerativeAgent:
        """Create an opponent agent by type string.

        Args:
            opponent_type: "T1" through "T10" (T9 raises NotImplementedError).
            agent_id: Agent ID to assign.
            instance: NegotiationInstance (required for T10).
            reservation: Disagreement utility.
        """
        t = opponent_type.upper()

        if t == "T1":
            return T1FixedThreshold(agent_id, threshold=kwargs.get("threshold", 0.7))
        elif t == "T2":
            return T2Boulware(agent_id, reservation)
        elif t == "T3":
            return T3Conceder(agent_id, reservation)
        elif t == "T4":
            return T4FrequencyBased(agent_id, reservation)
        elif t == "T5":
            return T5NashSeeking(agent_id, reservation)
        elif t == "T6":
            return T6ExpansionFriendly(agent_id, reservation)
        elif t == "T7":
            return T7ExpansionHostile(agent_id, reservation)
        elif t == "T8":
            return T8Myopic(agent_id, reservation)
        elif t == "T9":
            raise NotImplementedError(
                "T9 (Adaptive BOA) is not implemented. "
                "It is noted as future work in the paper."
            )
        elif t == "T10":
            if instance is None:
                raise ValueError("T10 requires an instance with bonus_params.")
            from negotiationbench.agents.legacy_adapter import BonusParams
            # Build BonusParams from instance for this agent_id
            bonuses = instance.agent_bonuses.get(agent_id, {})
            bonus_table = {}
            for issue_id, bf in bonuses.items():
                if bf.issue_type == "binary":
                    bonus_table[issue_id] = {v: bf.evaluate(v) for v in bf.params
                                             if isinstance(v, (int, float))}
                elif bf.issue_type == "continuous":
                    v_min = float(bf.params.get("v_min", 0.0))
                    v_max = float(bf.params.get("v_max", 1.0))
                    bonus_table[issue_id] = {
                        v_min: bf.evaluate(v_min),
                        v_max: bf.evaluate(v_max),
                    }
                elif bf.issue_type == "discrete":
                    bonus_table[issue_id] = {v: bf.evaluate(v) for v in bf.params
                                             if isinstance(v, (int, float, str))
                                             and str(v) not in ("alpha","v_min","v_max")}
                else:
                    bonus_table[issue_id] = {}
            bp = BonusParams(bonus_table)
            return T10Rational(
                agent_id, bp, reservation,
                cost_multiplier=kwargs.get("cost_multiplier", 1.0)
            )
        else:
            raise ValueError(f"Unknown opponent type: '{opponent_type}'. Use: {cls.TYPES}")

    @classmethod
    def all_types(cls) -> list:
        return cls.TYPES

    @classmethod
    def description(cls, t: str) -> str:
        descs = {
            "T1": "Fixed-threshold: accepts iff u ≥ constant threshold",
            "T2": "Boulware: slow time-dependent concession",
            "T3": "Conceder: fast time-dependent concession",
            "T4": "Frequency-based: BOA-style with opponent model",
            "T5": "Nash-seeking: accepts above reservation",
            "T6": "Expansion-friendly: always acknowledges (ESR analysis)",
            "T7": "Expansion-hostile: always rejects (ESR analysis)",
            "T8": "Myopic: maximises single-round utility",
            "T9": "Adaptive BOA: not implemented (future work)",
            "T10": "Rational: accepts expansion iff bonus ≥ cost (pseudo-LLM)",
        }
        return descs.get(t.upper(), "Unknown")


class StochasticAcceptor:
    """
    Stochastic opponent: acknowledges with probability sigmoid(bonus/cost).
    Bridges the gap between T6 (always ack) and T7 (always rej).
    """
    def __init__(self, agent_id, bonus_params, reservation, steepness=2.0):
        import random as _random
        self._agent_id = agent_id
        self._bp = bonus_params
        self._reservation = reservation
        self._steepness = steepness
        self._rng = _random.Random(agent_id * 7 + 42)

    def _p_ack(self, issue_id, cost):
        max_b = self._bp.max_bonus(issue_id)
        if cost <= 0:
            return 1.0
        import math
        x = self._steepness * (max_b / (cost + 1e-9) - 1.0)
        return 1.0 / (1.0 + math.exp(-x))

    def send_expansion_response(self, proposal):
        from negotiationbench.core.action import AcknowledgeExpansion, RejectExpansion
        p = self._p_ack(proposal.issue_id, proposal.cost_paid or 0.05)
        if self._rng.random() < p:
            return AcknowledgeExpansion(proposal.issue_id)
        return RejectExpansion(proposal.issue_id)

    def send_action(self, state):
        from negotiationbench.core.action import Accept, Propose
        self._last_round = getattr(self, '_last_round', 0) + 1
        return Propose(bid={self._agent_id: {'utility': self._reservation,
                                             'issue': [], 'region': []}})

    def receive_action(self, action, state):
        pass

    def on_space_expanded(self, issue):
        pass

    def on_negotiation_start(self, instance):
        pass
