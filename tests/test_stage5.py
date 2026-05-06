"""
Stage 5 unit tests: LLM dimension generator and ECB agent.
"""
import sys
sys.path.insert(0, ".")
from unittest.mock import MagicMock
from negotiationbench.core.utility_space import BidResult
from negotiationbench.core.latent_space import Issue


# ------------------------------------------------------------------
# LLM generator tests
# ------------------------------------------------------------------

class TestStubLLMClient:
    def test_returns_json(self):
        from negotiationbench.agents.llm_generator import StubLLMClient
        client = StubLLMClient("startup_acquisition")
        response = client.complete("sys", "user")
        import json
        data = json.loads(response)
        assert isinstance(data, list)
        assert len(data) > 0

    def test_default_domain(self):
        from negotiationbench.agents.llm_generator import StubLLMClient
        import json
        client = StubLLMClient("unknown_domain")
        data = json.loads(client.complete("sys", "user"))
        assert isinstance(data, list)


class TestCandidateIssue:
    def test_create(self):
        from negotiationbench.agents.llm_generator import CandidateIssue
        c = CandidateIssue("d1", "binary", [0, 1], "desc", "rationale")
        assert c.issue_id == "d1"
        assert c.valid is True


class TestLLMDimensionGenerator:
    def _make_gen(self, domain="startup_acquisition"):
        from negotiationbench.agents.llm_generator import (
            LLMDimensionGenerator, StubLLMClient,
        )
        client = StubLLMClient(domain)
        return LLMDimensionGenerator(client, domain, n_candidates=2)

    def test_propose_candidates(self):
        gen = self._make_gen()
        realized = [Issue("price", "continuous", [0.0, 100.0])]
        candidates = gen.propose_candidates(realized, [], 1, 100)
        assert len(candidates) > 0

    def test_candidates_have_required_fields(self):
        gen = self._make_gen()
        realized = [Issue("price", "continuous", [0.0, 100.0])]
        candidates = gen.propose_candidates(realized, [], 1, 100)
        for c in candidates:
            assert c.issue_id
            assert c.issue_type in ("binary", "discrete", "continuous")
            assert c.values

    def test_duplicate_issue_filtered(self):
        gen = self._make_gen()
        # If realized_issues contains one of the stub IDs, it should be filtered
        from negotiationbench.agents.llm_generator import StubLLMClient
        stubs = StubLLMClient("startup_acquisition")
        import json
        stub_ids = [item["issue_id"] for item in json.loads(stubs.complete("", ""))]
        # Use one stub ID as already realized
        realized = [Issue(stub_ids[0], "binary", [0, 1])]
        candidates = gen.propose_candidates(realized, [], 1, 100)
        candidate_ids = [c.issue_id for c in candidates]
        assert stub_ids[0] not in candidate_ids

    def test_estimate_expansion_value(self):
        gen = self._make_gen()
        from negotiationbench.agents.llm_generator import CandidateIssue
        c = CandidateIssue("d1", "binary", [0, 1], "", "")
        val = gen.estimate_expansion_value(c, bonus_a=10.0, time_remaining=0.5, expansion_cost=2.0)
        assert abs(val - 3.0) < 1e-9  # 10 × 0.5 - 2 = 3

    def test_to_issue(self):
        gen = self._make_gen()
        from negotiationbench.agents.llm_generator import CandidateIssue
        c = CandidateIssue("d1", "binary", [0, 1], "", "")
        issue = gen.to_issue(c, expansion_cost=5.0)
        assert issue.issue_id == "d1"
        assert issue.expansion_cost == 5.0

    def test_parse_malformed_json(self):
        from negotiationbench.agents.llm_generator import LLMDimensionGenerator, StubLLMClient
        class BadClient(StubLLMClient):
            def complete(self, system, user, max_tokens=500):
                return "not json at all"
        gen = LLMDimensionGenerator(BadClient(), "test")
        candidates = gen.propose_candidates([], [], 1, 10)
        assert candidates == []


# ------------------------------------------------------------------
# ECB agent tests
# ------------------------------------------------------------------

class TestECBAgent:
    def _make_ecb(self, bonus_table=None):
        from negotiationbench.agents.ecb_agent import ECBAgent
        from negotiationbench.agents.legacy_adapter import BonusParams

        mock_space = MagicMock()
        mock_space.num_issues = 2
        mock_space.domain_size = 10
        mock_space.get_bid_above_threshold.return_value = BidResult(
            agent_id=0, utility=60.0, issues=[0], regions=[[0, 10]]
        )

        if bonus_table is None:
            bonus_table = {"d1": {0: 0.0, 1: 20.0}, "d2": {0: 0.0, 1: 10.0}}
        bonus = BonusParams(bonus_table)

        return ECBAgent(
            agent_id=0,
            num_agents=2,
            reservation=0.3,
            utility_space=mock_space,
            bonus_params=bonus,
            k_discretize=3,
        )

    def test_get_agent(self):
        ecb = self._make_ecb()
        assert ecb is not None

    def test_receive_start(self):
        from negotiationbench.core.latent_space import IssueSet
        ecb = self._make_ecb()
        state = MagicMock()
        state.realized_space = IssueSet()
        ecb.receive_start(state)
        assert len(ecb._arm_stats) > 0

    def test_send_action_returns_action(self):
        from negotiationbench.core.action import Propose, Accept, Expand
        from negotiationbench.core.latent_space import IssueSet
        ecb = self._make_ecb()
        state = MagicMock()
        state.current_round = 5
        state.max_rounds = 100
        state.realized_space = IssueSet([Issue("price", "continuous", [0, 100])])
        ecb.receive_start(state)
        action = ecb.send_action(state)
        assert isinstance(action, (Propose, Accept, Expand))

    def test_accept_if_high_utility(self):
        from negotiationbench.core.action import Accept, Propose
        from negotiationbench.core.latent_space import IssueSet
        ecb = self._make_ecb()
        state = MagicMock()
        state.current_round = 50
        state.max_rounds = 100
        state.realized_space = IssueSet([])
        ecb.receive_start(state)
        # Set a high received utility
        ecb._last_received_utility = 0.99
        ecb._last_bid_from_opponent = {"dummy": {"utility": 0.99}}
        action = ecb.send_action(state)
        assert isinstance(action, Accept)

    def test_expansion_response_acknowledge(self):
        from negotiationbench.core.action import AcknowledgeExpansion
        from negotiationbench.core.latent_space import ExpansionProposal
        ecb = self._make_ecb()
        proposal = ExpansionProposal("d1", 1, 1, 2.0)
        resp = ecb.send_expansion_response(proposal)
        assert isinstance(resp, AcknowledgeExpansion)

    def test_on_space_expanded_updates_state(self):
        ecb = self._make_ecb()
        issue = Issue("d1", "binary", [0, 1])
        ecb.on_space_expanded(issue)
        assert "d1" in ecb._expanded_issues
        assert "d1" in ecb._expanded_this_run

    def test_ucb_gap_infinite_for_unexplored(self):
        from negotiationbench.core.latent_space import IssueSet
        ecb = self._make_ecb()
        state = MagicMock()
        state.realized_space = IssueSet([])
        ecb.receive_start(state)
        # No arms pulled yet → UCB gap = inf
        gap = ecb._compute_ucb_gap()
        assert gap == float("inf")

    def test_ucb_gap_finite_after_pulls(self):
        from negotiationbench.core.latent_space import IssueSet
        ecb = self._make_ecb()
        state = MagicMock()
        state.realized_space = IssueSet([])
        ecb.receive_start(state)
        # Pull all arms
        for stats in ecb._arm_stats.values():
            stats.n_pulls = 3
            stats.total_reward = 1.5
        ecb._total_turns = 10
        gap = ecb._compute_ucb_gap()
        assert 0 < gap < float("inf")

    def test_expansion_value_formula(self):
        """V_A_expand = bonus_A × time_remaining - c(d)"""
        ecb = self._make_ecb({"d1": {0: 0.0, 1: 20.0}})
        # max_bonus for d1 = 20.0
        # time_remaining = (100-50)/100 = 0.5
        # c(d) = 1.0 (default)
        # V = 20 × 0.5 - 1 = 9
        from negotiationbench.core.latent_space import IssueSet
        state = MagicMock()
        state.current_round = 50
        state.max_rounds = 100
        state.realized_space = IssueSet([])
        ecb.receive_start(state)
        for stats in ecb._arm_stats.values():
            stats.n_pulls = 5
            stats.total_reward = 1.0
        ecb._total_turns = 20

        # Pull best V_A_expand manually
        time_remaining = (100 - 50) / 100
        max_bonus = ecb._bonus_params.max_bonus("d1")
        v = max_bonus * time_remaining - 1.0
        assert abs(v - 9.0) < 1e-9


# ------------------------------------------------------------------
# OllamaClient tests (verify import and structure without server)
# ------------------------------------------------------------------

class TestOllamaClient:
    def test_import(self):
        from negotiationbench.agents.llm_generator import OllamaClient
        assert OllamaClient is not None

    def test_is_available_false_when_no_server(self):
        from negotiationbench.agents.llm_generator import OllamaClient
        # returns False in network-disabled environment
        result = OllamaClient.is_available("http://localhost:11434")
        assert result is False  # server is not running

    def test_complete_raises_when_no_server(self):
        from negotiationbench.agents.llm_generator import OllamaClient
        client = OllamaClient(model="llama3")
        try:
            client.complete("sys", "user")
            assert False, "Should have raised RuntimeError"
        except RuntimeError as e:
            assert "ollama" in str(e).lower() or "not reachable" in str(e).lower()

    def test_default_model(self):
        from negotiationbench.agents.llm_generator import OllamaClient
        client = OllamaClient()
        assert client._model == "llama3"

    def test_custom_model(self):
        from negotiationbench.agents.llm_generator import OllamaClient
        client = OllamaClient(model="mistral")
        assert client._model == "mistral"


# ------------------------------------------------------------------
# OpenAIClient tests
# ------------------------------------------------------------------

class TestOpenAIClient:
    def test_import(self):
        from negotiationbench.agents.llm_generator import OpenAIClient
        assert OpenAIClient is not None

    def test_raises_without_api_key(self):
        import os
        from negotiationbench.agents.llm_generator import OpenAIClient
        client = OpenAIClient(api_key=None)
        # Temporarily remove env var if set
        saved = os.environ.pop("OPENAI_API_KEY", None)
        try:
            client.complete("sys", "user")
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "OPENAI_API_KEY" in str(e)
        finally:
            if saved:
                os.environ["OPENAI_API_KEY"] = saved

    def test_default_model(self):
        from negotiationbench.agents.llm_generator import OpenAIClient
        client = OpenAIClient()
        assert client._model == "gpt-4o"


# ------------------------------------------------------------------
# RationalT10 tests
# ------------------------------------------------------------------

class TestRationalT10:
    def _make_evaluator(self):
        from negotiationbench.agents.llm_generator import RationalT10Evaluator
        from negotiationbench.agents.legacy_adapter import BonusParams
        bp = BonusParams({"d1": {0: 0.0, 1: 15.0}, "d2": {0: 0.0, 1: 3.0}})
        return RationalT10Evaluator(bp, cost_multiplier=1.0)

    def test_acknowledge_when_bonus_exceeds_cost(self):
        ev = self._make_evaluator()
        # d1: max_bonus=15 > cost=10 → acknowledge
        assert ev.should_acknowledge("d1", expansion_cost=10.0) is True

    def test_reject_when_bonus_below_cost(self):
        ev = self._make_evaluator()
        # d2: max_bonus=3 < cost=5 → reject
        assert ev.should_acknowledge("d2", expansion_cost=5.0) is False

    def test_exact_threshold(self):
        ev = self._make_evaluator()
        # d2: max_bonus=3 == cost=3 → acknowledge (>=)
        assert ev.should_acknowledge("d2", expansion_cost=3.0) is True

    def test_cost_multiplier(self):
        from negotiationbench.agents.llm_generator import RationalT10Evaluator
        from negotiationbench.agents.legacy_adapter import BonusParams
        bp = BonusParams({"d1": {0: 0.0, 1: 10.0}})
        ev = RationalT10Evaluator(bp, cost_multiplier=2.0)
        # bonus=10, cost=6, threshold=12 → reject
        assert ev.should_acknowledge("d1", expansion_cost=6.0) is False
        # bonus=10, cost=4, threshold=8 → acknowledge
        assert ev.should_acknowledge("d1", expansion_cost=4.0) is True

    def test_make_stub_client(self):
        from negotiationbench.agents.llm_generator import StubLLMClient
        ev = self._make_evaluator()
        stub = ev.make_llm_client_for_logging()
        assert isinstance(stub, StubLLMClient)
