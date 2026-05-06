"""
Stage 3 unit tests: action types, latent space manager, generative protocol,
and legacy adapter.
"""
import sys
sys.path.insert(0, ".")


# ------------------------------------------------------------------
# Action types
# ------------------------------------------------------------------

class TestActionTypes:
    def test_propose(self):
        from negotiationbench.core.action import Propose
        a = Propose(bid={"price": 100})
        assert a.bid["price"] == 100

    def test_accept(self):
        from negotiationbench.core.action import Accept
        a = Accept()
        assert isinstance(a, Accept)

    def test_expand(self):
        from negotiationbench.core.action import Expand
        a = Expand(issue_id="d1")
        assert a.issue_id == "d1"

    def test_end(self):
        from negotiationbench.core.action import End
        a = End()
        assert isinstance(a, End)

    def test_acknowledge(self):
        from negotiationbench.core.action import AcknowledgeExpansion
        a = AcknowledgeExpansion(issue_id="d1")
        assert a.issue_id == "d1"

    def test_reject(self):
        from negotiationbench.core.action import RejectExpansion
        a = RejectExpansion(issue_id="d1")
        assert a.issue_id == "d1"

    def test_termination_reason(self):
        from negotiationbench.core.action import TerminationReason
        assert TerminationReason.AGREEMENT != TerminationReason.TIMEOUT
        assert TerminationReason.OPT_OUT != TerminationReason.TIMEOUT


# ------------------------------------------------------------------
# Latent space manager
# ------------------------------------------------------------------

class TestLatentIssueManager:
    def _make_manager(self):
        from negotiationbench.core.latent_space import LatentIssueManager, Issue
        realized = [Issue("price", "continuous", [0, 100])]
        latent = [
            Issue("d1", "binary", [0, 1], expansion_cost=5.0),
            Issue("d2", "binary", [0, 1], expansion_cost=3.0),
        ]
        return LatentIssueManager(realized, latent)

    def test_initial_realized(self):
        m = self._make_manager()
        assert "price" in m.get_realized_space()
        assert "d1" not in m.get_realized_space()

    def test_initial_latent(self):
        m = self._make_manager()
        latent_ids = {i.issue_id for i in m.get_latent_issues()}
        assert "d1" in latent_ids
        assert "d2" in latent_ids

    def test_can_expand_valid(self):
        m = self._make_manager()
        m.begin_round(1)
        valid, reason = m.can_expand(agent_id=0, issue_id="d1")
        assert valid
        assert reason == ""

    def test_can_expand_nonexistent(self):
        m = self._make_manager()
        m.begin_round(1)
        valid, _ = m.can_expand(agent_id=0, issue_id="d99")
        assert not valid

    def test_one_expand_per_round(self):
        m = self._make_manager()
        m.begin_round(1)
        m.propose_expansion(agent_id=0, issue_id="d1")
        # Reject to clear proposal
        proposal = m.get_pending_proposal()
        m.reject_expansion(proposal)
        # Can't expand again same round
        valid, _ = m.can_expand(agent_id=0, issue_id="d2")
        assert not valid

    def test_expand_reset_next_round(self):
        m = self._make_manager()
        m.begin_round(1)
        m.propose_expansion(agent_id=0, issue_id="d1")
        proposal = m.get_pending_proposal()
        m.reject_expansion(proposal)
        m.begin_round(2)  # new round resets
        valid, _ = m.can_expand(agent_id=0, issue_id="d2")
        assert valid

    def test_cost_deducted_on_propose(self):
        m = self._make_manager()
        m.begin_round(1)
        m.propose_expansion(agent_id=0, issue_id="d1")
        assert m.get_total_expansion_costs(agent_id=0) == 5.0

    def test_reject_no_refund(self):
        m = self._make_manager()
        m.begin_round(1)
        m.propose_expansion(agent_id=0, issue_id="d1")
        proposal = m.get_pending_proposal()
        m.reject_expansion(proposal)
        assert m.get_total_expansion_costs(0) == 5.0  # no refund

    def test_acknowledge_schedules_next_round(self):
        from negotiationbench.core.latent_space import Issue
        m = self._make_manager()
        m.begin_round(1)
        m.propose_expansion(agent_id=0, issue_id="d1")
        proposal = m.get_pending_proposal()
        m.acknowledge_expansion(proposal)
        # Not biddable yet (still Round 1)
        assert "d1" not in m.get_realized_space()
        # After begin_round(2) it becomes biddable
        m.begin_round(2)
        assert "d1" in m.get_realized_space()

    def test_on_space_expanded_callback(self):
        m = self._make_manager()
        called_with = []
        m.register_on_space_expanded(lambda issue: called_with.append(issue.issue_id))
        m.begin_round(1)
        m.propose_expansion(agent_id=0, issue_id="d1")
        proposal = m.get_pending_proposal()
        m.acknowledge_expansion(proposal)
        # Callback should have been called immediately
        assert "d1" in called_with

    def test_reject_keeps_latent(self):
        m = self._make_manager()
        m.begin_round(1)
        m.propose_expansion(0, "d1")
        proposal = m.get_pending_proposal()
        m.reject_expansion(proposal)
        latent_ids = {i.issue_id for i in m.get_latent_issues()}
        assert "d1" in latent_ids  # still latent


# ------------------------------------------------------------------
# Legacy Adapter
# ------------------------------------------------------------------

class TestLegacyAgentAdapter:
    def _make_adapter(self, policy="always_acknowledge"):
        from negotiationbench.agents.legacy_adapter import (
            LegacyAgentAdapter, BonusParams,
        )
        from unittest.mock import MagicMock
        from negotiationbench.core.utility_space import BidResult

        mock_legacy = MagicMock()
        mock_space = MagicMock()
        mock_space.get_bid_above_threshold.return_value = BidResult(
            agent_id=0, utility=50.0, issues=[0], regions=[[0, 10]]
        )
        bonus = BonusParams({"d1": {0: 0.0, 1: 10.0}})
        return LegacyAgentAdapter(
            legacy_agent=mock_legacy,
            agent_id=0,
            utility_space=mock_space,
            bonus_params=bonus,
            expansion_response_policy=policy,
        )

    def test_always_acknowledge(self):
        from negotiationbench.core.action import AcknowledgeExpansion
        from negotiationbench.core.latent_space import ExpansionProposal
        adapter = self._make_adapter("always_acknowledge")
        proposal = ExpansionProposal("d1", 1, 1, 5.0)
        resp = adapter.send_expansion_response(proposal)
        assert isinstance(resp, AcknowledgeExpansion)

    def test_always_reject(self):
        from negotiationbench.core.action import RejectExpansion
        from negotiationbench.core.latent_space import ExpansionProposal
        adapter = self._make_adapter("always_reject")
        proposal = ExpansionProposal("d1", 1, 1, 5.0)
        resp = adapter.send_expansion_response(proposal)
        assert isinstance(resp, RejectExpansion)

    def test_random_policy(self):
        from negotiationbench.core.action import AcknowledgeExpansion, RejectExpansion
        from negotiationbench.core.latent_space import ExpansionProposal
        adapter = self._make_adapter("random")
        adapter._p = 1.0  # always acknowledge
        proposal = ExpansionProposal("d1", 1, 1, 5.0)
        resp = adapter.send_expansion_response(proposal)
        assert isinstance(resp, AcknowledgeExpansion)

    def test_on_space_expanded_updates_preferred(self):
        from negotiationbench.core.latent_space import Issue
        adapter = self._make_adapter()
        issue = Issue("d1", "binary", [0, 1])
        adapter.on_space_expanded(issue)
        # preferred value for d1 is 1 (bonus 10.0 > bonus 0.0)
        assert adapter._expanded_issues["d1"] == 1

    def test_bonus_params_preferred_value(self):
        from negotiationbench.agents.legacy_adapter import BonusParams
        from negotiationbench.core.latent_space import Issue
        bp = BonusParams({"d1": {0: 2.0, 1: 5.0, 2: 3.0}})
        issue = Issue("d1", "discrete", [0, 1, 2])
        assert bp.preferred_value(issue) == 1

    def test_invalid_policy_raises(self):
        from negotiationbench.core.latent_space import ExpansionProposal
        adapter = self._make_adapter("invalid_policy")
        proposal = ExpansionProposal("d1", 1, 1, 5.0)
        try:
            adapter.send_expansion_response(proposal)
            assert False, "Should have raised"
        except ValueError:
            pass


# ------------------------------------------------------------------
# Integration: simple 2-agent generative negotiation
# ------------------------------------------------------------------

class TestGenerativeProtocolIntegration:
    def test_agreement_on_first_accept(self):
        """Agent 1 always accepts → agreement on Round 1."""
        from negotiationbench.core.action import Accept, Propose
        from negotiationbench.core.action import TerminationReason, NegotiationOutcome
        from negotiationbench.core.generative_protocol import (
            AbstractGenerativeAgent, GenerativeNegotiationProtocol, NegotiationState,
        )
        from negotiationbench.core.latent_space import LatentIssueManager, Issue

        class ProposerAgent(AbstractGenerativeAgent):
            def receive_start(self, state): pass
            def send_action(self, state): return Propose(bid={"price": 50})
            def receive_action(self, action, state): pass
            def receive_end(self, outcome): self.outcome = outcome

        class AccepterAgent(AbstractGenerativeAgent):
            def receive_start(self, state): pass
            def send_action(self, state): return Accept()
            def receive_action(self, action, state): pass
            def receive_end(self, outcome): self.outcome = outcome

        a0, a1 = ProposerAgent(), AccepterAgent()
        mgr = LatentIssueManager(
            realized_issues=[Issue("price", "continuous", [0, 100])],
            latent_issues=[],
        )
        proto = GenerativeNegotiationProtocol([a0, a1], mgr, max_rounds=10)
        outcome, log = proto.run()
        assert outcome.reason == TerminationReason.AGREEMENT
        assert outcome.rounds_taken == 1

    def test_timeout(self):
        """Both agents only propose → timeout after T rounds."""
        from negotiationbench.core.action import Propose
        from negotiationbench.core.action import TerminationReason
        from negotiationbench.core.generative_protocol import (
            AbstractGenerativeAgent, GenerativeNegotiationProtocol, NegotiationState,
        )
        from negotiationbench.core.latent_space import LatentIssueManager, Issue

        class StubAgent(AbstractGenerativeAgent):
            def receive_start(self, state): pass
            def send_action(self, state): return Propose(bid={"price": 50})
            def receive_action(self, action, state): pass
            def receive_end(self, outcome): pass

        mgr = LatentIssueManager([], [])
        proto = GenerativeNegotiationProtocol([StubAgent(), StubAgent()], mgr, max_rounds=3)
        outcome, log = proto.run()
        assert outcome.reason == TerminationReason.TIMEOUT
        assert outcome.rounds_taken == 3

    def test_opt_out(self):
        """Agent issues End → OPT_OUT."""
        from negotiationbench.core.action import End
        from negotiationbench.core.action import TerminationReason
        from negotiationbench.core.generative_protocol import (
            AbstractGenerativeAgent, GenerativeNegotiationProtocol, NegotiationState,
        )
        from negotiationbench.core.latent_space import LatentIssueManager

        class EndAgent(AbstractGenerativeAgent):
            def receive_start(self, state): pass
            def send_action(self, state): return End()
            def receive_action(self, action, state): pass
            def receive_end(self, outcome): pass

        mgr = LatentIssueManager([], [])
        proto = GenerativeNegotiationProtocol([EndAgent(), EndAgent()], mgr, max_rounds=10)
        outcome, _ = proto.run()
        assert outcome.reason == TerminationReason.OPT_OUT
        assert outcome.rounds_taken == 1

    def test_expand_and_acknowledge(self):
        """Agent 0 expands d1; agent 1 always acknowledges.
        d1 should become biddable in Round 2."""
        from negotiationbench.core.action import Expand, Propose, Accept
        from negotiationbench.core.action import AcknowledgeExpansion
        from negotiationbench.core.generative_protocol import (
            AbstractGenerativeAgent, GenerativeNegotiationProtocol, NegotiationState,
        )
        from negotiationbench.core.latent_space import (
            LatentIssueManager, Issue, ExpansionProposal,
        )

        expanded_issues = []

        class ExpanderAgent(AbstractGenerativeAgent):
            def __init__(self): self.round = 0
            def receive_start(self, state): pass
            def send_action(self, state):
                self.round += 1
                if self.round == 1:
                    return Expand(issue_id="d1")
                return Propose(bid={"price": 50})
            def receive_action(self, action, state): pass
            def on_space_expanded(self, issue):
                expanded_issues.append(issue.issue_id)
            def receive_end(self, outcome): pass

        class AckAgent(AbstractGenerativeAgent):
            def receive_start(self, state): pass
            def send_action(self, state): return Propose(bid={"price": 40})
            def receive_action(self, action, state): pass
            def send_expansion_response(self, proposal):
                return AcknowledgeExpansion(proposal.issue_id)
            def receive_end(self, outcome): pass

        realized = [Issue("price", "continuous", [0, 100])]
        latent = [Issue("d1", "binary", [0, 1], expansion_cost=2.0)]
        mgr = LatentIssueManager(realized, latent)
        proto = GenerativeNegotiationProtocol([ExpanderAgent(), AckAgent()], mgr, max_rounds=5)
        outcome, log = proto.run()

        # on_space_expanded should have been called
        assert "d1" in expanded_issues
        # cost should have been deducted
        assert mgr.get_total_expansion_costs(0) == 2.0
