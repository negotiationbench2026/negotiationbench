"""
Action types for NegotiationBench.

Defines the complete action space for generative negotiation:
  Main actions (issued by send_action):
    Propose(bid)  — submit a bid over the current realized space
    Accept        — accept the opponent's most recent bid
    Expand(d)     — propose latent issue d into the realized space
    End           — unilateral opt-out (disagreement)

  Expansion sub-protocol (immediate obligation, not a main Turn):
    AcknowledgeExpansion(issue_id)  — accept the expansion proposal
    RejectExpansion(issue_id)       — decline the expansion proposal

Protocol rules (enforced by NegotiationProtocol):
  - Turns are sequential; one agent acts at a time.
  - At most one Expand per Round per agent.
  - Expansion takes effect at the start of Round t+1 (not the current Round).
  - on_space_expanded(d) is broadcast immediately after Acknowledge
    for internal state updates, but bidding on d begins next Round.
  - B cannot substitute End for ExpansionResponse; End is only valid
    as a main action on the agent's own Turn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


# ------------------------------------------------------------------
# Bid type alias
# ------------------------------------------------------------------

Bid = Dict[str, Any]   # issue_id -> value representation


# ------------------------------------------------------------------
# Main actions
# ------------------------------------------------------------------

@dataclass(frozen=True)
class Propose:
    """Submit a bid over the current realized issue space."""
    bid: Dict


@dataclass(frozen=True)
class Accept:
    """Accept the most recent bid from the opponent.

    Negotiation ends with agreement; outcome = opponent's last bid.
    """
    pass


@dataclass(frozen=True)
class Expand:
    """Propose a latent issue d into the realized space.

    The expansion cost c(d) is deducted immediately upon issuance.
    The opponent must respond with AcknowledgeExpansion or RejectExpansion
    before taking their own Turn.
    Bidding on d begins from Round t+1 (NOT the current Round).
    """
    issue_id: str


@dataclass(frozen=True)
class End:
    """Unilateral opt-out: terminates negotiation with disagreement.

    Both agents receive their disagreement utility d_i.
    This is a deliberate strategic choice, distinct from Timeout (T3).
    End can only be issued as a main action on the agent's own Turn,
    NOT as a substitute for ExpansionResponse.
    """
    pass


# ------------------------------------------------------------------
# Expansion sub-protocol responses
# ------------------------------------------------------------------

@dataclass(frozen=True)
class AcknowledgeExpansion:
    """Accept an expansion proposal.

    After acknowledgement:
      - protocol broadcasts on_space_expanded(issue_id) to all agents
        (for internal state updates only)
      - issue_id becomes biddable from Round t+1
    """
    issue_id: str


@dataclass(frozen=True)
class RejectExpansion:
    """Decline an expansion proposal.

    The issue remains latent. The expansion cost c(d) paid by the
    proposing agent is NOT refunded.
    """
    issue_id: str


# ------------------------------------------------------------------
# Type aliases
# ------------------------------------------------------------------

Action = Union[Propose, Accept, Expand, End]
ExpansionResponse = Union[AcknowledgeExpansion, RejectExpansion]


# ------------------------------------------------------------------
# Outcome types
# ------------------------------------------------------------------

from enum import Enum, auto


class TerminationReason(Enum):
    AGREEMENT = auto()   # An agent issued Accept
    OPT_OUT = auto()     # An agent issued End
    TIMEOUT = auto()     # Round counter reached T


@dataclass
class NegotiationOutcome:
    """Result of a completed negotiation session."""
    reason: TerminationReason
    agreement_bid: Optional[Dict] = None
    rounds_taken: int = 0
    acting_agent_id: Optional[int] = None  # who triggered termination
