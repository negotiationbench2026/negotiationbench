"""
Latent issue space manager for generative negotiation.

Manages the separation between realized issues (D_R) and latent issues (D_L),
handles expansion proposals, and broadcasts space change notifications.

Key design rules enforced here:
  - Expansion cost is deducted immediately on Expand(d)
  - Acknowledgement → issue enters D_R from Round t+1
  - Rejection → issue stays in D_L, cost not refunded
  - At most one Expand per Round per agent
  - on_space_expanded is broadcast to all registered listeners
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set


# ------------------------------------------------------------------
# Issue data types
# ------------------------------------------------------------------

@dataclass
class Issue:
    """A single negotiation issue (realized or latent)."""
    issue_id: str
    issue_type: str          # "binary", "discrete", "continuous"
    values: List             # possible values (discrete) or [min, max] (continuous)
    expansion_cost: float = 0.0


@dataclass
class IssueSet:
    """The current set of realized issues."""
    issues: List[Issue] = field(default_factory=list)

    @property
    def issue_ids(self) -> Set[str]:
        return {iss.issue_id for iss in self.issues}

    def add(self, issue: Issue) -> None:
        if issue.issue_id not in self.issue_ids:
            self.issues.append(issue)

    def __contains__(self, issue_id: str) -> bool:
        return issue_id in self.issue_ids

    def __len__(self) -> int:
        return len(self.issues)


@dataclass
class ExpansionProposal:
    """An active expansion proposal awaiting a response."""
    issue_id: str
    proposing_agent_id: int
    round_proposed: int
    cost_paid: float


# ------------------------------------------------------------------
# LatentIssueManager
# ------------------------------------------------------------------

SpaceExpandedCallback = Callable[[Issue], None]


class LatentIssueManager:
    """
    Manages realized and latent issue spaces for generative negotiation.

    Responsibilities:
      - Track which issues are realized (D_R) and latent (D_L)
      - Handle Expand(d) proposals and their responses
      - Deduct expansion costs immediately on proposal
      - Broadcast on_space_expanded to all registered agents
      - Enforce "at most one Expand per Round per agent"
      - Track which issues become biddable from which round

    Args:
        realized_issues: Initial set of realized issues (D_R at t=0).
        latent_issues: Full set of latent issues (D_L).
    """

    def __init__(
        self,
        realized_issues: List[Issue],
        latent_issues: List[Issue],
    ) -> None:
        self._realized = IssueSet(list(realized_issues))
        self._latent: Dict[str, Issue] = {iss.issue_id: iss for iss in latent_issues}

        # Active expansion proposal (at most one per Round)
        self._pending_proposal: Optional[ExpansionProposal] = None

        # Agents that have already issued Expand this Round
        self._expanded_this_round: Set[int] = set()

        # Issues that are acknowledged but not yet biddable (pending Round t+1)
        self._pending_realized: List[tuple] = []  # (Issue, effective_round)

        # Callbacks: called immediately on acknowledgement for state updates
        self._on_space_expanded_callbacks: List[SpaceExpandedCallback] = []

        # Expansion cost tracking per agent
        self._total_expansion_costs: Dict[int, float] = {}

        # Current round (updated by protocol)
        self._current_round: int = 0

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_on_space_expanded(self, callback: SpaceExpandedCallback) -> None:
        """Register a callback to be called when an expansion is confirmed."""
        self._on_space_expanded_callbacks.append(callback)

    # ------------------------------------------------------------------
    # Round lifecycle
    # ------------------------------------------------------------------

    def begin_round(self, round_number: int) -> None:
        """Called by the protocol at the start of each Round.

        Activates any issues that became biddable this round.
        """
        self._current_round = round_number
        self._expanded_this_round.clear()

        # Activate pending issues whose effective round has arrived
        newly_activated = [
            (iss, eff_round) for iss, eff_round in self._pending_realized
            if eff_round <= round_number
        ]
        for issue, _ in newly_activated:
            self._realized.add(issue)
            self._pending_realized = [
                (i, r) for i, r in self._pending_realized
                if i.issue_id != issue.issue_id
            ]

    # ------------------------------------------------------------------
    # Expand action handling
    # ------------------------------------------------------------------

    def can_expand(self, agent_id: int, issue_id: str) -> tuple[bool, str]:
        """Check whether an Expand action is valid.

        Returns:
            (valid, reason) — reason is empty string if valid.
        """
        if agent_id in self._expanded_this_round:
            return False, "At most one Expand per Round per agent"
        if issue_id not in self._latent:
            return False, f"Issue '{issue_id}' is not latent"
        if self._pending_proposal is not None:
            return False, "Expansion proposal already pending this turn"
        return True, ""

    def propose_expansion(
        self,
        agent_id: int,
        issue_id: str,
    ) -> ExpansionProposal:
        """Record an Expand(d) action and create the pending proposal.

        The expansion cost is deducted immediately.

        Args:
            agent_id: Agent issuing the Expand action.
            issue_id: The latent issue being proposed.

        Returns:
            The active ExpansionProposal.

        Raises:
            ValueError if the expansion is not valid.
        """
        valid, reason = self.can_expand(agent_id, issue_id)
        if not valid:
            raise ValueError(f"Invalid expansion: {reason}")

        issue = self._latent[issue_id]
        cost = issue.expansion_cost

        # Deduct cost immediately
        self._total_expansion_costs[agent_id] = (
            self._total_expansion_costs.get(agent_id, 0.0) + cost
        )
        self._expanded_this_round.add(agent_id)

        proposal = ExpansionProposal(
            issue_id=issue_id,
            proposing_agent_id=agent_id,
            round_proposed=self._current_round,
            cost_paid=cost,
        )
        self._pending_proposal = proposal
        return proposal

    def acknowledge_expansion(self, proposal: ExpansionProposal) -> Issue:
        """Accept the pending expansion proposal.

        The issue is scheduled to become biddable from Round t+1.
        on_space_expanded callbacks are called immediately (for internal
        state updates), but the issue is not in the realized set until
        the next Round begins.

        Args:
            proposal: The active ExpansionProposal to acknowledge.

        Returns:
            The Issue that was expanded.
        """
        if self._pending_proposal is None or self._pending_proposal.issue_id != proposal.issue_id:
            raise ValueError("No matching pending proposal")

        issue = self._latent.pop(proposal.issue_id)
        effective_round = self._current_round + 1

        # Schedule for activation at start of Round t+1
        self._pending_realized.append((issue, effective_round))
        self._pending_proposal = None

        # Broadcast immediately (for internal state updates only)
        for callback in self._on_space_expanded_callbacks:
            callback(issue)

        return issue

    def reject_expansion(self, proposal: ExpansionProposal) -> None:
        """Reject the pending expansion proposal.

        The issue stays latent. The cost already paid is NOT refunded.
        """
        if self._pending_proposal is None or self._pending_proposal.issue_id != proposal.issue_id:
            raise ValueError("No matching pending proposal")
        self._pending_proposal = None
        # Cost already deducted; no refund

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_realized_space(self) -> IssueSet:
        """Return the current realized issue set (biddable now)."""
        return self._realized

    def get_latent_issues(self) -> List[Issue]:
        """Return all remaining latent issues (oracle access only)."""
        return list(self._latent.values())

    def get_expansion_cost(self, issue_id: str) -> float:
        """Return the expansion cost for a latent issue."""
        if issue_id not in self._latent:
            raise KeyError(f"Issue '{issue_id}' not in latent space")
        return self._latent[issue_id].expansion_cost

    def get_total_expansion_costs(self, agent_id: int) -> float:
        """Return total expansion costs paid by an agent so far."""
        return self._total_expansion_costs.get(agent_id, 0.0)

    def has_pending_proposal(self) -> bool:
        """True if an expansion proposal is awaiting a response."""
        return self._pending_proposal is not None

    def get_pending_proposal(self) -> Optional[ExpansionProposal]:
        return self._pending_proposal

    def is_biddable(self, issue_id: str) -> bool:
        """True if the issue is currently biddable (in realized space)."""
        return issue_id in self._realized
