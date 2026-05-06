"""
Legacy agent adapter for NegotiationBench.

Wraps existing ANAC/Genius-compatible agents (Tier 1 and Tier 2) to conform
to the AbstractGenerativeAgent interface.

Key design:
  - Legacy agents never issue Expand or End
  - Expansion proposals are handled by a configurable policy
  - on_space_expanded triggers UtilitySpace update (add_issue)
  - Bid completion adds preferred values for newly realized issues
  - Utility evaluation uses full design utility (base + bonus)

Expansion Response Policies:
  "always_acknowledge"  — default; accept every expansion proposal
  "always_reject"       — stress-test; reject every proposal
  "random(p)"           — accept with probability p
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional

from negotiationbench.core.action import (
    Accept, Action, AcknowledgeExpansion, End, Expand, ExpansionResponse,
    NegotiationOutcome, Propose, RejectExpansion,
)
from negotiationbench.core.generative_protocol import (
    AbstractGenerativeAgent, NegotiationState,
)
from negotiationbench.core.latent_space import ExpansionProposal, Issue
from negotiationbench.core.utility_space import BidResult, UtilitySpace


# ------------------------------------------------------------------
# Bonus parameter store (known from t=0 under Option A)
# ------------------------------------------------------------------

class BonusParams:
    """Stores bonus_i(d, v) for all latent issues.

    Under Option A (utility revelation model), each agent receives
    its complete design utility function at t=0, including bonuses
    for all latent issues.

    Args:
        bonus_table: {issue_id: {value: bonus_value}}
    """

    def __init__(self, bonus_table: Dict[str, Dict[Any, float]]) -> None:
        self._table = bonus_table

    def get_bonus(self, issue_id: str, value: Any) -> float:
        return float(self._table.get(issue_id, {}).get(value, 0.0))

    def preferred_value(self, issue: Issue) -> Any:
        """Return argmax_v bonus_i(issue, v) — agent's unconstrained optimum."""
        if issue.issue_id not in self._table:
            # No bonus info → pick first value
            return issue.values[0] if issue.values else 0

        bonuses = self._table[issue.issue_id]
        if not bonuses:
            return issue.values[0] if issue.values else 0

        return max(bonuses, key=lambda v: bonuses[v])

    def max_bonus(self, issue_id: str) -> float:
        bonuses = self._table.get(issue_id, {})
        return max(bonuses.values(), default=0.0)


# ------------------------------------------------------------------
# LegacyAgentAdapter
# ------------------------------------------------------------------

class LegacyAgentAdapter(AbstractGenerativeAgent):
    """
    Wraps a legacy agent (ANAC/Jupiter-style) to conform to
    the AbstractGenerativeAgent interface.

    The legacy agent never issues Expand or End.
    Expansion proposals are handled by a configurable policy.
    Bid completion appends preferred values for newly realized issues.
    Utility evaluation includes bonus terms for expanded issues.

    Args:
        legacy_agent: Any agent with send_action() / receive_action() methods.
        agent_id: This adapter's agent ID.
        utility_space: The base utility space (D_R at t=0).
        bonus_params: Bonus parameters for all latent issues (known at t=0).
        expansion_response_policy: "always_acknowledge", "always_reject",
            or "random" (use expansion_response_p for probability).
        expansion_response_p: Acknowledge probability when policy="random".
    """

    def __init__(
        self,
        legacy_agent: Any,
        agent_id: int,
        utility_space: UtilitySpace,
        bonus_params: BonusParams,
        expansion_response_policy: str = "always_acknowledge",
        expansion_response_p: float = 0.5,
    ) -> None:
        self._agent = legacy_agent
        self.agent_id = agent_id
        self._utility_space = utility_space
        self._bonus_params = bonus_params
        self._policy = expansion_response_policy
        self._p = expansion_response_p

        # Tracks newly realized issues since t=0 (populated by on_space_expanded)
        self._expanded_issues: Dict[str, Any] = {}  # issue_id -> preferred value

    # ------------------------------------------------------------------
    # AbstractGenerativeAgent implementation
    # ------------------------------------------------------------------

    def receive_start(self, state: NegotiationState) -> None:
        """Initialize the legacy agent."""
        if hasattr(self._agent, "receive_start_negotiation"):
            self._agent.receive_start_negotiation()

    def send_action(self, state: NegotiationState) -> Action:
        """Translate legacy agent output to generative protocol action.

        Legacy agents return Offer or Accept.
        This adapter translates to Propose or Accept.
        Legacy agents NEVER issue Expand or End.
        """
        legacy_action = self._agent.send_action()

        # Handle Jupiter-style agentAction
        if hasattr(legacy_action, "get_bid"):
            # It's an Offer-type action
            bid = legacy_action.get_bid()
            completed_bid = self._complete_bid(bid)
            return Propose(bid=completed_bid)

        # Handle src.zip-style: returns (accept_flag, bid_info) tuple
        if isinstance(legacy_action, tuple):
            accept_flag, bid_info = legacy_action
            if accept_flag == 1:
                return Accept()
            completed_bid = self._complete_bid_info(bid_info)
            return Propose(bid=completed_bid)

        # Handle dict-style bid (already in NegotiationBench format)
        if isinstance(legacy_action, dict):
            completed_bid = self._complete_bid_info(legacy_action)
            return Propose(bid=completed_bid)

        # Fallback: generate a bid from utility space
        result = self._utility_space.get_bid_above_threshold()
        completed_bid = self._bid_result_to_dict(result)
        return Propose(bid=completed_bid)

    def receive_action(self, action: Action, state: NegotiationState) -> None:
        """Forward relevant actions to the legacy agent.

        Expansion-related actions (Expand, AcknowledgeExpansion, RejectExpansion)
        are swallowed — the legacy agent is unaware of the expansion mechanism.
        """
        if isinstance(action, Propose):
            # Forward as a bid to the legacy agent
            if hasattr(self._agent, "receive_action"):
                self._agent.receive_action(action.bid, state.current_round, state.max_rounds)
        elif isinstance(action, End):
            if hasattr(self._agent, "receive_end_negotiation"):
                self._agent.receive_end_negotiation()
        # Expand / AcknowledgeExpansion / RejectExpansion: swallow silently

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        """Apply the configured expansion response policy."""
        if self._policy == "always_acknowledge":
            return AcknowledgeExpansion(proposal.issue_id)
        elif self._policy == "always_reject":
            return RejectExpansion(proposal.issue_id)
        elif self._policy == "random":
            if random.random() < self._p:
                return AcknowledgeExpansion(proposal.issue_id)
            return RejectExpansion(proposal.issue_id)
        raise ValueError(f"Unknown expansion_response_policy: '{self._policy}'")

    def on_space_expanded(self, issue: Issue) -> None:
        """Called immediately after expansion is confirmed (③ fix).

        Updates the adapter's internal tracking of expanded issues.
        Bid completion will use preferred_value for this issue from
        the next Turn onwards.

        Note: this is called for internal state updates only.
        The issue becomes biddable from Round t+1, not the current Round.
        """
        preferred = self._bonus_params.preferred_value(issue)
        self._expanded_issues[issue.issue_id] = preferred

    def receive_end(self, outcome: NegotiationOutcome) -> None:
        if hasattr(self._agent, "receive_end_negotiation"):
            self._agent.receive_end_negotiation()

    # ------------------------------------------------------------------
    # Bid completion (Sub-problem 2)
    # ------------------------------------------------------------------

    def _complete_bid(self, legacy_bid: Any) -> Dict:
        """Complete a Jupiter-style bid by adding expanded issue values."""
        completed: Dict = dict(legacy_bid) if isinstance(legacy_bid, dict) else {}

        for issue_id, preferred_value in self._expanded_issues.items():
            if issue_id not in completed:
                completed[issue_id] = preferred_value

        return {
            self.agent_id: {
                "utility": self._compute_full_utility(completed),
                "bid": completed,
            }
        }

    def _complete_bid_info(self, bid_info: Dict) -> Dict:
        """Complete a src.zip-style bid_info dict."""
        # bid_info: {agent_id: {utility, issue, region}}
        if self.agent_id in bid_info:
            agent_info = dict(bid_info[self.agent_id])
            # Add expanded issue preferred values
            for issue_id, preferred_value in self._expanded_issues.items():
                extra = {issue_id: preferred_value}
                if "extra_values" not in agent_info:
                    agent_info["extra_values"] = {}
                agent_info["extra_values"].update(extra)
            bid_info = dict(bid_info)
            bid_info[self.agent_id] = agent_info
        return bid_info

    def _bid_result_to_dict(self, result: BidResult) -> Dict:
        """Convert BidResult to dict format with expanded issue values."""
        return {
            self.agent_id: {
                "utility": result.utility,
                "issue": result.issues,
                "region": result.regions,
                "extra_values": dict(self._expanded_issues),
            }
        }

    def _compute_full_utility(self, bid: Dict) -> float:
        """Compute utility = base_utility + Σ bonus_i(d, bid[d]) (Sub-problem 1)."""
        # Base utility from utility space (approximated)
        base_result = self._utility_space.get_bid_above_threshold()
        base_utility = base_result.utility

        # Add bonus for each expanded issue
        bonus_total = 0.0
        for issue_id, value in self._expanded_issues.items():
            bid_value = bid.get(issue_id, value)
            bonus_total += self._bonus_params.get_bonus(issue_id, bid_value)

        return base_utility + bonus_total
