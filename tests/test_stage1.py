"""
Stage 1 unit tests: verify the core engine components work correctly.
"""

import pytest
from pathlib import Path


# ------------------------------------------------------------------
# ConstraintDict tests
# ------------------------------------------------------------------

class TestConstraintDict:
    def test_import(self) -> None:
        from negotiationbench.core.constraint_dict import ConstraintDict, load_constraint_dict
        assert ConstraintDict is not None
        assert load_constraint_dict is not None

    def test_dataclasses(self) -> None:
        from negotiationbench.core.constraint_dict import IssueConstraint, ConstraintGroup
        issue = IssueConstraint(issue_id=1, min_value=0.0, max_value=10.0)
        assert issue.issue_id == 1
        group = ConstraintGroup()
        group.issues.append(issue)
        assert len(group.issues) == 1


# ------------------------------------------------------------------
# UtilitySpace tests
# ------------------------------------------------------------------

class TestUtilitySpace:
    def test_import(self) -> None:
        from negotiationbench.core.utility_space import UtilitySpace, BidResult
        assert UtilitySpace is not None

    def test_bid_result(self) -> None:
        from negotiationbench.core.utility_space import BidResult
        result = BidResult(agent_id=0, utility=42.0, issues=[1, 2], regions=[[0, 10], [0, 5]])
        assert result.utility == 42.0
        assert result.agent_id == 0

    def test_constraint_satisfied(self) -> None:
        from negotiationbench.core.utility_space import UtilitySpace
        # issue 0 = value 5, range [0, 10] → satisfied
        assert UtilitySpace._constraint_satisfied([5, 3], [0], [[0, 10]]) is True
        # issue 0 = value 5, range [6, 10] → not satisfied
        assert UtilitySpace._constraint_satisfied([5, 3], [0], [[6, 10]]) is False


# ------------------------------------------------------------------
# Agent tests
# ------------------------------------------------------------------

class TestAgents:
    def test_import(self) -> None:
        from negotiationbench.agents.agent import (
            AbstractAgent, TimeDependentAgent, BoulwareAgent, ConcederAgent
        )
        assert TimeDependentAgent is not None

    def test_boulware_concession(self) -> None:
        from negotiationbench.agents.agent import BoulwareAgent
        from unittest.mock import MagicMock
        mock_space = MagicMock()
        agent = BoulwareAgent(
            agent_id=0,
            num_agents=2,
            threshold_list={0: 0.8},
            utility_space=mock_space,
        )
        # Boulware: near T/2 should still be close to threshold
        val_early = agent.get_concession_value(1, 100)
        val_late = agent.get_concession_value(90, 100)
        assert val_early > val_late  # concedes over time
        assert agent.get_name() == "BoulwareAgent"

    def test_conceder_concession(self) -> None:
        from negotiationbench.agents.agent import ConcederAgent
        from unittest.mock import MagicMock
        mock_space = MagicMock()
        agent = ConcederAgent(
            agent_id=0,
            num_agents=2,
            threshold_list={0: 0.8},
            utility_space=mock_space,
        )
        val_early = agent.get_concession_value(1, 100)
        val_late = agent.get_concession_value(90, 100)
        assert val_early > val_late
        assert agent.get_name() == "ConcederAgent"


# ------------------------------------------------------------------
# Protocol tests
# ------------------------------------------------------------------

class TestProtocol:
    def test_import(self) -> None:
        from negotiationbench.core.protocol import (
            NegotiationProtocol, TurnScheduler, Outcome, TerminationReason
        )
        assert NegotiationProtocol is not None

    def test_turn_scheduler_sequential(self) -> None:
        from negotiationbench.core.protocol import TurnScheduler
        scheduler = TurnScheduler(num_agents=3, order="sequential")
        order = scheduler.get_turn_order()
        assert order == [0, 1, 2]

    def test_turn_scheduler_random(self) -> None:
        from negotiationbench.core.protocol import TurnScheduler
        scheduler = TurnScheduler(num_agents=3, order="random")
        order = scheduler.get_turn_order()
        assert sorted(order) == [0, 1, 2]

    def test_extract_utility(self) -> None:
        from negotiationbench.core.protocol import NegotiationProtocol
        bid = {0: {"utility": 42.0, "issue": [1], "region": [[0, 10]]}}
        util = NegotiationProtocol._extract_utility(bid, sender_id=0, receiver_id=1)
        assert util == 42.0

    def test_outcome_timeout(self) -> None:
        from negotiationbench.core.protocol import Outcome, TerminationReason
        outcome = Outcome(reason=TerminationReason.TIMEOUT, rounds_taken=100)
        assert outcome.reason == TerminationReason.TIMEOUT
        assert outcome.agreement_bid is None
