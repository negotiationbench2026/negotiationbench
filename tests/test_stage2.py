"""
Stage 2 unit tests: strategy library agents.
"""

import math
from unittest.mock import MagicMock, patch
from negotiationbench.core.utility_space import BidResult


# ------------------------------------------------------------------
# OpponentModel tests
# ------------------------------------------------------------------

class TestFrequencyOpponentModel:
    def test_import(self) -> None:
        from negotiationbench.core.opponent_model import FrequencyOpponentModel
        model = FrequencyOpponentModel(num_issues=3)
        assert model.num_bids_seen == 0
        assert model.average_utility_offered == 0.0

    def test_update(self) -> None:
        from negotiationbench.core.opponent_model import FrequencyOpponentModel
        model = FrequencyOpponentModel(num_issues=2)
        bid = BidResult(agent_id=1, utility=50.0, issues=[0, 1], regions=[[0, 10], [5, 15]])
        model.update(bid, utility_for_opponent=50.0)
        assert model.num_bids_seen == 1
        assert model.last_bid is not None

    def test_concession_rate_insufficient_history(self) -> None:
        from negotiationbench.core.opponent_model import FrequencyOpponentModel
        model = FrequencyOpponentModel(num_issues=2)
        assert model.estimate_opponent_concession_rate() == 0.0

    def test_concession_rate_decreasing(self) -> None:
        from negotiationbench.core.opponent_model import FrequencyOpponentModel
        model = FrequencyOpponentModel(num_issues=2)
        dummy_bid = BidResult(agent_id=1, utility=0.0, issues=[], regions=[])
        model.update(dummy_bid, 90.0)
        model.update(dummy_bid, 80.0)
        model.update(dummy_bid, 70.0)
        rate = model.estimate_opponent_concession_rate()
        assert rate < 0  # decreasing = negative rate

    def test_issue_frequency_model(self) -> None:
        from negotiationbench.core.opponent_model import IssueFrequencyModel
        m = IssueFrequencyModel(issue_id=0)
        m.update(5)
        m.update(5)
        m.update(3)
        assert m.frequency(5) == pytest.approx(2/3)
        assert m.most_frequent() == 5


# ------------------------------------------------------------------
# Strategy agents tests
# ------------------------------------------------------------------

class TestFrequencyBasedAgent:
    def test_import(self) -> None:
        from negotiationbench.agents.strategy_agents import FrequencyBasedAgent
        assert FrequencyBasedAgent is not None

    def test_get_name(self) -> None:
        from negotiationbench.agents.strategy_agents import FrequencyBasedAgent
        mock_space = MagicMock()
        mock_space.num_issues = 3
        agent = FrequencyBasedAgent(0, 2, {0: 0.5}, mock_space)
        assert agent.get_name() == "FrequencyBasedAgent"

    def test_concession_decreases(self) -> None:
        from negotiationbench.agents.strategy_agents import FrequencyBasedAgent
        mock_space = MagicMock()
        mock_space.num_issues = 3
        agent = FrequencyBasedAgent(0, 2, {0: 0.3}, mock_space, concession_beta=0.5)
        early = agent.get_concession_value(1, 100)
        late = agent.get_concession_value(80, 100)
        assert early > late

    def test_receive_action_accept(self) -> None:
        from negotiationbench.agents.strategy_agents import FrequencyBasedAgent
        mock_space = MagicMock()
        mock_space.num_issues = 3
        mock_space.get_bid_above_threshold.return_value = BidResult(0, 70.0, [0], [[0, 10]])
        agent = FrequencyBasedAgent(0, 2, {0: 0.5}, mock_space)
        accept, _ = agent.receive_action(utility=0.9, current_round=50, max_rounds=100)
        assert accept == 1

    def test_receive_action_reject(self) -> None:
        from negotiationbench.agents.strategy_agents import FrequencyBasedAgent
        mock_space = MagicMock()
        mock_space.num_issues = 3
        mock_space.get_bid_above_threshold.return_value = BidResult(0, 70.0, [0], [[0, 10]])
        agent = FrequencyBasedAgent(0, 2, {0: 0.8}, mock_space)
        # Early round → threshold ≈ 1.0, utility 0.1 → reject
        accept, _ = agent.receive_action(utility=0.1, current_round=1, max_rounds=100)
        assert accept == 0


class TestNashSeekingAgent:
    def test_import(self) -> None:
        from negotiationbench.agents.strategy_agents import NashSeekingAgent
        assert NashSeekingAgent is not None

    def test_get_name(self) -> None:
        from negotiationbench.agents.strategy_agents import NashSeekingAgent
        mock_space = MagicMock()
        mock_space.num_issues = 3
        mock_space.get_bid_above_threshold.return_value = BidResult(0, 50.0, [0], [[0, 10]])
        agent = NashSeekingAgent(0, 2, {0: 0.3}, mock_space)
        assert agent.get_name() == "NashSeekingAgent"

    def test_accept_above_reservation(self) -> None:
        from negotiationbench.agents.strategy_agents import NashSeekingAgent
        mock_space = MagicMock()
        mock_space.num_issues = 3
        mock_space.get_bid_above_threshold.return_value = BidResult(0, 50.0, [0], [[0, 10]])
        agent = NashSeekingAgent(0, 2, {0: 0.3}, mock_space)
        accept, _ = agent.receive_action(0.5, 10, 100)
        assert accept == 1

    def test_reject_below_reservation(self) -> None:
        from negotiationbench.agents.strategy_agents import NashSeekingAgent
        mock_space = MagicMock()
        mock_space.num_issues = 3
        mock_space.get_bid_above_threshold.return_value = BidResult(0, 50.0, [0], [[0, 10]])
        agent = NashSeekingAgent(0, 2, {0: 0.5}, mock_space)
        accept, _ = agent.receive_action(0.3, 10, 100)
        assert accept == 0


# ------------------------------------------------------------------
# Bandit agents tests
# ------------------------------------------------------------------

class TestDiscretizer:
    def test_cartesian_product(self) -> None:
        from negotiationbench.agents.bandit_agents import _cartesian_product
        result = _cartesian_product([[1, 2], [3, 4]])
        assert len(result) == 4
        assert [1, 3] in result
        assert [2, 4] in result

    def test_discretizer_arm_count(self) -> None:
        from negotiationbench.agents.bandit_agents import BidSpaceDiscretizer
        mock_space = MagicMock()
        mock_space.num_issues = 2
        mock_space.get_bid_above_threshold.return_value = BidResult(0, 50.0, [], [])
        disc = BidSpaceDiscretizer(mock_space, k=3)
        arms = disc.get_arms()
        assert len(arms) == 3 ** 2  # k^num_issues

    def test_arm_stats(self) -> None:
        from negotiationbench.agents.bandit_agents import ArmStats
        stats = ArmStats()
        assert stats.n_pulls == 0
        assert stats.mean_reward == 0.0
        stats.n_pulls = 4
        stats.total_reward = 8.0
        assert stats.mean_reward == 2.0


class TestDiscretizedUCBAgent:
    def _make_agent(self) -> "DiscretizedUCBAgent":
        from negotiationbench.agents.bandit_agents import DiscretizedUCBAgent
        mock_space = MagicMock()
        mock_space.num_issues = 2
        mock_space.get_bid_above_threshold.return_value = BidResult(0, 60.0, [0], [[0, 10]])
        return DiscretizedUCBAgent(0, 2, 0.3, mock_space, k=3)

    def test_get_name(self) -> None:
        agent = self._make_agent()
        assert agent.get_name() == "DiscretizedUCBAgent"

    def test_send_action_returns_bid(self) -> None:
        agent = self._make_agent()
        bid = agent.send_action()
        assert 0 in bid
        assert "utility" in bid[0]

    def test_receive_action_accept(self) -> None:
        agent = self._make_agent()
        accept, _ = agent.receive_action(0.9, 1, 100)
        assert accept == 1

    def test_receive_action_reject(self) -> None:
        agent = self._make_agent()
        accept, _ = agent.receive_action(0.1, 1, 100)
        assert accept == 0

    def test_ucb_selects_all_arms(self) -> None:
        """UCB1 must pull each arm at least once before exploiting."""
        agent = self._make_agent()
        agent._initialize_if_needed()
        # First k^2 = 9 selections should be all distinct arms
        selected = set()
        for _ in range(len(agent._arms)):
            arm_id = agent._select_arm()
            selected.add(arm_id)
            agent._stats[arm_id].n_pulls = 1
            agent._stats[arm_id].total_reward = 0.5
        assert len(selected) == len(agent._arms)


class TestDiscretizedThompsonAgent:
    def _make_agent(self) -> "DiscretizedThompsonAgent":
        from negotiationbench.agents.bandit_agents import DiscretizedThompsonAgent
        mock_space = MagicMock()
        mock_space.num_issues = 2
        mock_space.get_bid_above_threshold.return_value = BidResult(0, 60.0, [0], [[0, 10]])
        return DiscretizedThompsonAgent(0, 2, 0.3, mock_space, k=3)

    def test_get_name(self) -> None:
        agent = self._make_agent()
        assert agent.get_name() == "DiscretizedThompsonAgent"

    def test_send_action_returns_bid(self) -> None:
        agent = self._make_agent()
        bid = agent.send_action()
        assert 0 in bid

    def test_posterior_updates(self) -> None:
        agent = self._make_agent()
        agent._initialize_if_needed()
        agent._last_arm_id = 0
        # simulate accept
        agent.receive_action(0.9, 1, 100)
        assert agent._stats[0].n_success >= 1

    def test_posterior_failure(self) -> None:
        agent = self._make_agent()
        agent._initialize_if_needed()
        agent._last_arm_id = 0
        # simulate reject
        agent.receive_action(0.0, 1, 100)
        assert agent._stats[0].n_failure >= 1


# ─── need pytest for approx ──────────────────────────────────────
import pytest
