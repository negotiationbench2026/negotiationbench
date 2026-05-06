"""
Generative negotiation protocol.

Implements the full protocol for generative negotiation with expandable
action spaces, including:
  - Sequential Turn/Round structure
  - Expand sub-protocol (immediate obligation, resolved within A's Turn)
  - End action (unilateral opt-out, immediate termination)
  - on_space_expanded broadcast after Acknowledge
  - "At most one Expand per Round" enforcement
  - Expansion takes effect at Round t+1

AbstractGenerativeAgent interface:
  send_action(state)                         → Action
  receive_action(action, state)              → None
  send_expansion_response(proposal)          → ExpansionResponse
  on_space_expanded(issue)                   → None  (default: no-op)
  receive_end(outcome)                       → None
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from negotiationbench.core.action import (
    Accept, Action, AcknowledgeExpansion, End, Expand, ExpansionResponse,
    NegotiationOutcome, Propose, RejectExpansion, TerminationReason,
)
from negotiationbench.core.latent_space import (
    ExpansionProposal, Issue, IssueSet, LatentIssueManager,
)


# ------------------------------------------------------------------
# Negotiation state (passed to agents each Turn)
# ------------------------------------------------------------------

@dataclass
class NegotiationState:
    """Observable state passed to agents on each Turn."""
    current_round: int
    max_rounds: int
    realized_space: IssueSet
    last_bid: Optional[Dict] = None
    acting_agent_id: Optional[int] = None
    expansion_history: List[str] = field(default_factory=list)  # acknowledged issue_ids


# ------------------------------------------------------------------
# Abstract generative agent interface
# ------------------------------------------------------------------

from abc import ABC, abstractmethod


class AbstractGenerativeAgent(ABC):
    """Interface all NegotiationBench agents must implement."""

    @abstractmethod
    def receive_start(self, state: NegotiationState) -> None:
        """Called once before Round 1 begins."""

    @abstractmethod
    def send_action(self, state: NegotiationState) -> Action:
        """Return one of: Propose(bid), Accept, Expand(issue_id), End."""

    @abstractmethod
    def receive_action(self, action: Action, state: NegotiationState) -> None:
        """Called when the opponent takes an action on their Turn."""

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        """Called when the opponent issues Expand(d).

        Must return AcknowledgeExpansion or RejectExpansion.
        Default: always acknowledge.
        """
        return AcknowledgeExpansion(proposal.issue_id)

    def on_space_expanded(self, issue: Issue) -> None:
        """Called immediately after an expansion is confirmed.

        For internal state updates only. The issue becomes biddable
        from Round t+1, NOT the current Round.
        Default: no-op.
        """

    @abstractmethod
    def receive_end(self, outcome: NegotiationOutcome) -> None:
        """Called when negotiation terminates for any reason."""


# ------------------------------------------------------------------
# Turn and Round log
# ------------------------------------------------------------------

@dataclass
class TurnLog:
    round_number: int
    acting_agent_id: int
    action: Action
    expansion_response: Optional[ExpansionResponse] = None
    expansion_issue: Optional[str] = None   # issue_id if expansion confirmed
    terminated: bool = False
    termination_reason: Optional[TerminationReason] = None


# ------------------------------------------------------------------
# Generative negotiation protocol
# ------------------------------------------------------------------

class GenerativeNegotiationProtocol:
    """
    Full generative negotiation protocol.

    Manages Turn/Round lifecycle, expansion sub-protocol, and
    termination conditions.

    Termination:
      T1: An agent issues Accept → agreement
      T2: An agent issues End   → disagreement (opt-out)
      T3: Round counter reaches T after all Turns → timeout

    Args:
        agents: Agents in agent_id order (index = agent_id).
        latent_manager: Manages the latent issue space.
        max_rounds: Maximum number of full Rounds.
    """

    def __init__(
        self,
        agents: List[AbstractGenerativeAgent],
        latent_manager: LatentIssueManager,
        max_rounds: int = 100,
    ) -> None:
        self.agents = agents
        self.num_agents = len(agents)
        self.latent_manager = latent_manager
        self.max_rounds = max_rounds

        # Register on_space_expanded callbacks for all agents
        for agent in agents:
            self.latent_manager.register_on_space_expanded(agent.on_space_expanded)

        self._turn_log: List[TurnLog] = []
        self._last_bid: Optional[Dict] = None
        self._expansion_history: List[str] = []

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> tuple[NegotiationOutcome, List[TurnLog]]:
        """Execute the negotiation and return outcome + turn log."""
        initial_state = self._make_state(round_number=1)
        for agent in self.agents:
            agent.receive_start(initial_state)

        for round_num in range(1, self.max_rounds + 1):
            self.latent_manager.begin_round(round_num)

            for agent_id in range(self.num_agents):
                state = self._make_state(round_num, acting_agent_id=agent_id)
                outcome = self._execute_turn(agent_id, round_num, state)
                if outcome is not None:
                    for agent in self.agents:
                        agent.receive_end(outcome)
                    return outcome, self._turn_log

        # Timeout
        outcome = NegotiationOutcome(
            reason=TerminationReason.TIMEOUT,
            rounds_taken=self.max_rounds,
        )
        for agent in self.agents:
            agent.receive_end(outcome)
        return outcome, self._turn_log

    # ------------------------------------------------------------------
    # Single Turn execution
    # ------------------------------------------------------------------

    def _execute_turn(
        self,
        agent_id: int,
        round_num: int,
        state: NegotiationState,
    ) -> Optional[NegotiationOutcome]:
        """Execute one agent's Turn. Return outcome if negotiation ends."""

        agent = self.agents[agent_id]
        action = agent.send_action(state)
        turn_log = TurnLog(round_number=round_num, acting_agent_id=agent_id, action=action)

        # ── T2: End ──────────────────────────────────────────────────
        if isinstance(action, End):
            turn_log.terminated = True
            turn_log.termination_reason = TerminationReason.OPT_OUT
            self._turn_log.append(turn_log)
            return NegotiationOutcome(
                reason=TerminationReason.OPT_OUT,
                rounds_taken=round_num,
                acting_agent_id=agent_id,
            )

        # ── T1: Accept ───────────────────────────────────────────────
        if isinstance(action, Accept):
            if self._last_bid is None:
                # Can't accept if no bid has been made yet; treat as Propose
                action = agent.send_action(state)  # re-ask; edge case
            else:
                turn_log.terminated = True
                turn_log.termination_reason = TerminationReason.AGREEMENT
                self._turn_log.append(turn_log)
                return NegotiationOutcome(
                    reason=TerminationReason.AGREEMENT,
                    agreement_bid=self._last_bid,
                    rounds_taken=round_num,
                    acting_agent_id=agent_id,
                )

        # ── Expand ───────────────────────────────────────────────────
        if isinstance(action, Expand):
            outcome = self._handle_expansion(agent_id, action, round_num, turn_log, state)
            self._turn_log.append(turn_log)
            if outcome is not None:
                return outcome
            # Expansion resolved; turn is complete (whether ack or rej)
            # Notify other agents of the Expand attempt
            for other_id, other_agent in enumerate(self.agents):
                if other_id != agent_id:
                    other_agent.receive_action(action, self._make_state(round_num))
            return None

        # ── Propose ──────────────────────────────────────────────────
        if isinstance(action, Propose):
            self._last_bid = action.bid

            # Notify all other agents
            for other_id, other_agent in enumerate(self.agents):
                if other_id != agent_id:
                    other_agent.receive_action(action, self._make_state(round_num))

        self._turn_log.append(turn_log)
        return None

    # ------------------------------------------------------------------
    # Expansion sub-protocol
    # ------------------------------------------------------------------

    def _handle_expansion(
        self,
        agent_id: int,
        action: Expand,
        round_num: int,
        turn_log: TurnLog,
        state: NegotiationState,
    ) -> Optional[NegotiationOutcome]:
        """Handle Expand sub-protocol within A's Turn.

        Returns None if resolved normally.
        Returns NegotiationOutcome only if opponent issues End
        (which is NOT valid here — End is a main action, not a response).
        """
        # Validate
        valid, reason = self.latent_manager.can_expand(agent_id, action.issue_id)
        if not valid:
            # Invalid expansion → treat as no-op Propose
            # (agents should validate before calling; this is a safety fallback)
            return None

        # Propose expansion (cost deducted immediately)
        proposal = self.latent_manager.propose_expansion(agent_id, action.issue_id)
        turn_log.expansion_issue = action.issue_id

        # All other agents must respond (in sequential order)
        for other_id, other_agent in enumerate(self.agents):
            if other_id == agent_id:
                continue

            response = other_agent.send_expansion_response(proposal)
            turn_log.expansion_response = response

            # Note: End is NOT valid as an ExpansionResponse.
            # Agents that want to End must do so on their own Turn.

            if isinstance(response, AcknowledgeExpansion):
                # Confirm expansion; on_space_expanded broadcast happens here
                self.latent_manager.acknowledge_expansion(proposal)
                self._expansion_history.append(action.issue_id)
                turn_log.expansion_issue = action.issue_id
                # Issue becomes biddable from Round t+1 (handled by begin_round)
                break  # bilateral: first acknowledgement confirms expansion

            elif isinstance(response, RejectExpansion):
                self.latent_manager.reject_expansion(proposal)
                break  # bilateral: first rejection cancels expansion

        return None

    # ------------------------------------------------------------------
    # State builder
    # ------------------------------------------------------------------

    def _make_state(
        self,
        round_number: int,
        acting_agent_id: Optional[int] = None,
    ) -> NegotiationState:
        return NegotiationState(
            current_round=round_number,
            max_rounds=self.max_rounds,
            realized_space=self.latent_manager.get_realized_space(),
            last_bid=self._last_bid,
            acting_agent_id=acting_agent_id,
            expansion_history=list(self._expansion_history),
        )
