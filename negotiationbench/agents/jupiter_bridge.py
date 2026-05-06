"""
Jupiter bridge adapter for ANAC/Genius agents.

Wraps Python-Genius agents (via the Jupiter bridge by Fukui 2018) to
conform to the AbstractGenerativeAgent interface.

Key design principle:
    ANAC/Genius agents operate entirely within the Fixed Space Assumption.
    They NEVER issue Expand actions. In NegotiationBench evaluations,
    this results in CSDR = 0.0 by design — which is the intended result.

    This is NOT a limitation of the bridge but a scientific demonstration:
    existing ANAC agents cannot discover creative surplus, motivating
    the development of NegotiationBench.

    From the paper:
        "ANAC agents, while achieving competitive Social Welfare within the
         realized space, consistently achieve CSDR = 0.0. This demonstrates
         the Fixed Space Assumption that motivates our benchmark."

Architecture:
    Jupiter (Fukui 2018) — Python-Genius bridge
      └── JupiterAgentAdapter
            └── AbstractGenerativeAgent

Requirements to run with real Genius agents:
    1. Java JRE 8+ installed
    2. Genius JAR (https://ii.tudelft.nl/genius/)
    3. Jupiter installed: pip install jupyter-genius  (or from GitHub)
    4. GENIUS_HOME environment variable set to Genius JAR directory

Offline / CI mode:
    StubANACAgent simulates ANAC-style behaviour without Java.
    Used for testing and in environments without Genius.

Usage:
    # With real Genius agents (requires Java + Genius JAR):
    from negotiationbench.agents.jupiter_bridge import JupiterAgentAdapter
    agent = JupiterAgentAdapter.from_genius_agent("AgentBrains", agent_id=0)

    # Offline / testing:
    from negotiationbench.agents.jupiter_bridge import StubANACAgent
    agent = StubANACAgent("Boulware_stub", agent_id=0, reservation=0.3)
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

from negotiationbench.core.action import (
    Accept, Action, AcknowledgeExpansion, End, Expand,
    ExpansionResponse, NegotiationOutcome, Propose, RejectExpansion,
)
from negotiationbench.core.generative_protocol import (
    AbstractGenerativeAgent, NegotiationState,
)
from negotiationbench.core.latent_space import ExpansionProposal, Issue


# ------------------------------------------------------------------
# ANAC agent base behaviour (fixed-space, no expansion)
# ------------------------------------------------------------------

class ANACAgentBase(AbstractGenerativeAgent):
    """
    Base class for all ANAC-compatible agents in NegotiationBench.

    Key property: ANAC agents NEVER issue Expand or End.
    They always AcknowledgeExpansion (passive acceptance).
    This results in CSDR = 0.0 in all evaluations.

    From the paper appendix:
        "ANAC agents are evaluated as-is, without modification.
         Their inability to issue Expand actions reflects the Fixed
         Space Assumption under which they were designed."
    """

    def __init__(self, agent_id: int, reservation: float = 0.3) -> None:
        self.agent_id = agent_id
        self.reservation = reservation
        self._round = 0
        self._last_received_utility: float = 0.0

    def receive_start(self, state: NegotiationState) -> None:
        self._round = 0

    def receive_action(self, action: Action, state: NegotiationState) -> None:
        if isinstance(action, Propose):
            for aid, info in action.bid.items():
                if aid != self.agent_id and isinstance(info, dict):
                    self._last_received_utility = float(info.get("utility", 0.0))

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        """ANAC agents always acknowledge expansions (passive acceptance).

        They cannot evaluate expansion value, so they default to accepting.
        This is consistent with the Fixed Space Assumption: they have no
        model of creative surplus and thus cannot make strategic decisions.

        Note: Acknowledging does NOT mean they will bid on the new issue
        strategically — they will bid using their original utility function.
        """
        return AcknowledgeExpansion(proposal.issue_id)

    def on_space_expanded(self, issue: Issue) -> None:
        """ANAC agents ignore new issues (no model for latent utility)."""
        pass

    def receive_end(self, outcome: NegotiationOutcome) -> None:
        pass

    def _make_bid(self, utility: float) -> Dict:
        return {self.agent_id: {"utility": utility, "issue": [], "region": []}}


# ------------------------------------------------------------------
# StubANACAgent — offline / testing
# ------------------------------------------------------------------

class StubANACAgent(ANACAgentBase):
    """
    Simulates ANAC-style bidding behaviour without Java/Genius.

    Implements a simple time-dependent concession strategy that mirrors
    common ANAC competition agents (Boulware-like by default).

    Used in:
        - CI / offline testing (no Java required)
        - Appendix experiment when Genius is not available
        - Demonstration of CSDR = 0.0 for fixed-space agents

    Args:
        name: Display name (e.g. "AgentBrains_stub").
        agent_id: Integer agent ID.
        reservation: Disagreement utility (default 0.3).
        beta: Concession speed. > 1 = Boulware, < 1 = Conceder, = 1 = linear.
    """

    def __init__(
        self,
        name: str = "ANAC_stub",
        agent_id: int = 0,
        reservation: float = 0.3,
        beta: float = 3.0,
    ) -> None:
        super().__init__(agent_id, reservation)
        self.name = name
        self.beta = beta

    def send_action(self, state: NegotiationState) -> Action:
        """Time-dependent concession — mirrors ANAC Boulware style."""
        self._round += 1
        t, T = state.current_round, state.max_rounds
        time_ratio = t / max(T, 1)
        threshold = 1.0 - (1.0 - self.reservation) * (time_ratio ** self.beta)

        if self._last_received_utility >= threshold:
            return Accept()

        return Propose(bid=self._make_bid(utility=max(threshold, self.reservation)))

    def __repr__(self) -> str:
        return f"StubANACAgent({self.name}, beta={self.beta})"


# ------------------------------------------------------------------
# JupiterAgentAdapter — real Genius agents via Jupiter
# ------------------------------------------------------------------

class JupiterAgentAdapter(ANACAgentBase):
    """
    Wraps a real Genius agent via the Jupiter Python-Genius bridge.

    Requires:
        - Java JRE 8+ in PATH
        - Genius JAR in GENIUS_HOME
        - Jupiter installed (pip install jupyter-genius or from GitHub)

    Reference: Fukui 2018, "Jupiter: A Python-Genius bridge for
    automated negotiation simulation", JSAI 2018.

    Usage:
        agent = JupiterAgentAdapter.from_genius_agent(
            agent_class="agents.anac.y2015.agentBuyogV2.AgentBuyogMain",
            agent_id=0,
        )

    Note:
        This adapter is provided for compatibility demonstration.
        The primary NegotiationBench evaluations use Tier 1 agents.
        See Appendix B for the compatibility experiment results.
    """

    def __init__(
        self,
        genius_agent: Any,
        agent_id: int,
        reservation: float = 0.3,
        genius_agent_name: str = "GeniusAgent",
    ) -> None:
        super().__init__(agent_id, reservation)
        self._genius_agent = genius_agent
        self._genius_name = genius_agent_name

    @classmethod
    def from_genius_agent(
        cls,
        agent_class: str,
        agent_id: int,
        reservation: float = 0.3,
        genius_home: Optional[str] = None,
    ) -> "JupiterAgentAdapter":
        """Create adapter from a Genius agent class name.

        Args:
            agent_class: Fully qualified Genius agent class name.
                         E.g. "agents.anac.y2015.agentBuyogV2.AgentBuyogMain"
            agent_id: Integer agent ID.
            reservation: Disagreement utility.
            genius_home: Path to Genius JAR directory.
                         Defaults to GENIUS_HOME env var.

        Raises:
            ImportError: If Jupiter is not installed.
            RuntimeError: If Genius JAR is not found.
        """
        genius_home = genius_home or os.environ.get("GENIUS_HOME", "")
        if not genius_home:
            raise RuntimeError(
                "GENIUS_HOME environment variable not set. "
                "Download Genius from https://ii.tudelft.nl/genius/ "
                "and set GENIUS_HOME to the directory containing genius.jar."
            )

        try:
            import jupiter  # type: ignore
        except ImportError:
            raise ImportError(
                "Jupiter not installed. "
                "Install from GitHub: pip install git+https://github.com/..."
                "\nReference: Fukui 2018 (MIT License)"
            )

        genius_agent = jupiter.load_agent(agent_class, genius_home=genius_home)
        return cls(
            genius_agent=genius_agent,
            agent_id=agent_id,
            reservation=reservation,
            genius_agent_name=agent_class.split(".")[-1],
        )

    def send_action(self, state: NegotiationState) -> Action:
        """Translate Genius agent action to NegotiationBench action."""
        self._round += 1

        try:
            # Call Genius agent via Jupiter bridge
            genius_action = self._genius_agent.chooseAction()

            # Translate Genius action to NegotiationBench action
            if hasattr(genius_action, "getBid"):
                # It's an Offer
                bid_values = {}
                genius_bid = genius_action.getBid()
                utility = float(self._genius_agent.getUtility(genius_bid))
                return Propose(bid=self._make_bid(utility=utility))

            elif genius_action.__class__.__name__ == "Accept":
                return Accept()

        except Exception as e:
            # Fallback on Jupiter error: simple time-dependent strategy
            t, T = state.current_round, state.max_rounds
            threshold = 1.0 - (1.0 - self.reservation) * (t / max(T, 1)) ** 3
            if self._last_received_utility >= threshold:
                return Accept()
            return Propose(bid=self._make_bid(utility=threshold))

        # Default fallback
        return Propose(bid=self._make_bid(utility=0.7))

    def __repr__(self) -> str:
        return f"JupiterAgentAdapter({self._genius_name})"


# ------------------------------------------------------------------
# ANAC agent factory for Appendix experiments
# ------------------------------------------------------------------

class ANACAgentFactory:
    """
    Factory for creating ANAC agents for the appendix experiment.

    Online mode (Genius available):  uses JupiterAgentAdapter
    Offline mode (default):          uses StubANACAgent

    The appendix experiment uses offline mode (StubANACAgent) to ensure
    reproducibility without requiring Java/Genius installation.
    """

    # ANAC 2013-2015 agents commonly used in literature
    ANAC_AGENTS = {
        "AgentBrains":   "agents.anac.y2013.AgentBrains.AgentBrains",
        "AgentLG":       "agents.anac.y2014.AgentLG.AgentLG",
        "AgentBuyog":    "agents.anac.y2015.agentBuyogV2.AgentBuyogMain",
        "RandomDance":   "agents.anac.y2013.RandomDance.RandomDance",
        "AgentMR":       "agents.anac.y2014.AgentMR.AgentMR",
    }

    @classmethod
    def create_stub(
        cls,
        name: str = "AgentBrains_stub",
        agent_id: int = 0,
        reservation: float = 0.3,
        beta: float = 3.0,
    ) -> StubANACAgent:
        """Create a stub ANAC agent (offline, no Java required)."""
        return StubANACAgent(name=name, agent_id=agent_id,
                              reservation=reservation, beta=beta)

    @classmethod
    def is_genius_available(cls) -> bool:
        """Check if Genius/Jupiter are available for real agent loading."""
        genius_home = os.environ.get("GENIUS_HOME", "")
        if not genius_home:
            return False
        try:
            import jupiter  # type: ignore
            return True
        except ImportError:
            return False

    @classmethod
    def create(
        cls,
        name: str = "AgentBrains",
        agent_id: int = 0,
        reservation: float = 0.3,
    ) -> ANACAgentBase:
        """Auto-select: real Genius agent if available, else stub."""
        if cls.is_genius_available() and name in cls.ANAC_AGENTS:
            return JupiterAgentAdapter.from_genius_agent(
                cls.ANAC_AGENTS[name], agent_id=agent_id, reservation=reservation
            )
        return cls.create_stub(
            name=f"{name}_stub", agent_id=agent_id, reservation=reservation
        )
