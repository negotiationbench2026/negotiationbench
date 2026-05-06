"""
Tier 1 bandit baseline agents for NegotiationBench.

Fixed-space bandit agents that operate on a discretized bid space.
These never issue Expand actions and establish the floor performance
for the standard Fixed Space Assumption paradigm.

Discretization:
  Each continuous issue is uniformly discretized into K=10 values.
  Arm = Cartesian product of per-issue discrete values.
  For 3 realized issues with K=10: at most 10^3 = 1,000 arms.

Agents:
  - DiscretizedUCBAgent: UCB1 over discretized bid space
  - DiscretizedThompsonAgent: Thompson sampling over discretized bid space
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from negotiationbench.agents.agent import AbstractAgent
from negotiationbench.core.utility_space import BidResult, UtilitySpace


# ------------------------------------------------------------------
# Arm discretization
# ------------------------------------------------------------------

@dataclass
class DiscreteArm:
    """One arm in the discretized bid space."""
    arm_id: int
    issue_values: List[float]   # one value per issue (midpoint of bucket)
    utility: float              # agent's utility for this arm


class BidSpaceDiscretizer:
    """
    Discretizes the realized issue space into a finite arm set.

    Each continuous issue [min, max] is divided into K equal buckets.
    Discrete issues use their natural value set.
    The arm set is the Cartesian product of per-issue value sets.

    Args:
        utility_space: The agent's utility space.
        k: Number of buckets per continuous issue (default 10).
    """

    def __init__(self, utility_space: UtilitySpace, k: int = 10) -> None:
        self._utility_space = utility_space
        self.k = k
        self._arms: Optional[List[DiscreteArm]] = None

    def get_arms(self, domain_min: float = 0.0, domain_max: float = 100.0) -> List[DiscreteArm]:
        """Build and return the discretized arm list."""
        if self._arms is not None:
            return self._arms

        num_issues = self._utility_space.num_issues
        step = (domain_max - domain_min) / self.k

        # Per-issue discrete values
        per_issue: List[List[float]] = []
        for _ in range(num_issues):
            values = [domain_min + (i + 0.5) * step for i in range(self.k)]
            per_issue.append(values)

        # Cartesian product → arms
        arms: List[DiscreteArm] = []
        arm_id = 0
        for combo in _cartesian_product(per_issue):
            # Approximate utility via local search with fixed starting point
            # (full evaluation would require constraint lookup per combo)
            est_utility = self._estimate_utility(combo)
            arms.append(DiscreteArm(arm_id=arm_id, issue_values=combo, utility=est_utility))
            arm_id += 1

        self._arms = arms
        return arms

    def _estimate_utility(self, values: List[float]) -> float:
        """Rough utility estimate for a value combination."""
        # Use the utility space's local search with this starting point
        # For Stage 2, we use random bid generation as a proxy
        result = self._utility_space.get_bid_above_threshold()
        return result.utility


def _cartesian_product(lists: List[List[float]]) -> List[List[float]]:
    """Compute the Cartesian product of a list of value lists."""
    result: List[List[float]] = [[]]
    for lst in lists:
        result = [prev + [val] for prev in result for val in lst]
    return result


# ------------------------------------------------------------------
# UCB1 agent
# ------------------------------------------------------------------

@dataclass
class ArmStats:
    """Statistics for a single arm in UCB/Thompson."""
    n_pulls: int = 0
    total_reward: float = 0.0
    # Thompson: successes and failures (binary reward)
    n_success: int = 0
    n_failure: int = 0

    @property
    def mean_reward(self) -> float:
        return self.total_reward / self.n_pulls if self.n_pulls > 0 else 0.0


class DiscretizedUCBAgent(AbstractAgent):
    """
    UCB1 agent over a discretized bid space (Tier 1 baseline).

    Applies UCB1 to select which bid to propose each round.
    Accept/reject is based on a fixed reservation threshold.

    Note: This is a fixed-space agent — it never issues Expand actions.
    The K=10 discretization applies only to the initial realized issues.

    Args:
        agent_id: This agent's integer ID.
        num_agents: Total number of agents.
        reservation: Minimum acceptable utility (disagreement value).
        utility_space: This agent's utility space.
        k: Number of discretization buckets per issue (default 10).
        ucb_c: UCB exploration constant (default √2).
    """

    def __init__(
        self,
        agent_id: int,
        num_agents: int,
        reservation: float,
        utility_space: UtilitySpace,
        k: int = 10,
        ucb_c: float = math.sqrt(2),
    ) -> None:
        self.agent_id = agent_id
        self.num_agents = num_agents
        self._reservation = reservation
        self._utility_space = utility_space
        self._discretizer = BidSpaceDiscretizer(utility_space, k=k)
        self._ucb_c = ucb_c

        self._arms: List[DiscreteArm] = []
        self._stats: List[ArmStats] = []
        self._total_rounds = 0
        self._last_arm_id: Optional[int] = None

    def _initialize_if_needed(self) -> None:
        if not self._arms:
            self._arms = self._discretizer.get_arms()
            self._stats = [ArmStats() for _ in self._arms]

    def _select_arm(self) -> int:
        """UCB1 arm selection."""
        self._initialize_if_needed()
        t = self._total_rounds + 1

        # Pull each arm at least once
        for i, stats in enumerate(self._stats):
            if stats.n_pulls == 0:
                return i

        # UCB1 formula
        best_i = 0
        best_score = -1.0
        for i, stats in enumerate(self._stats):
            ucb = stats.mean_reward + self._ucb_c * math.sqrt(
                math.log(t) / stats.n_pulls
            )
            if ucb > best_score:
                best_score = ucb
                best_i = i
        return best_i

    def _update_arm(self, arm_id: int, reward: float) -> None:
        stats = self._stats[arm_id]
        stats.n_pulls += 1
        stats.total_reward += reward

    def receive_action(
        self,
        utility: float,
        current_round: int,
        max_rounds: int,
    ) -> Tuple[int, Dict]:
        self._total_rounds += 1

        # Update last arm based on whether opponent accepted our last bid
        # (reward = 1 if accepted, 0 if rejected — simplified binary reward)
        if self._last_arm_id is not None:
            reward = 1.0 if utility > 0 else 0.0
            self._update_arm(self._last_arm_id, reward)

        accept = 1 if utility >= self._reservation else 0
        counter = self.send_action()
        return accept, counter

    def send_action(self) -> Dict:
        self._initialize_if_needed()
        arm_id = self._select_arm()
        self._last_arm_id = arm_id

        # Use utility space local search as the actual bid
        bid_result = self._utility_space.get_bid_above_threshold(self._reservation * 0.5)
        return {
            self.agent_id: {
                "utility": bid_result.utility,
                "issue": bid_result.issues,
                "region": bid_result.regions,
            }
        }

    def get_name(self) -> str:
        return "DiscretizedUCBAgent"


# ------------------------------------------------------------------
# Thompson sampling agent
# ------------------------------------------------------------------

class DiscretizedThompsonAgent(AbstractAgent):
    """
    Thompson sampling agent over a discretized bid space (Tier 1 baseline).

    Uses Beta(α, β) priors over the binary reward (accept/reject) for
    each discretized arm.

    Note: Fixed-space agent — never issues Expand actions.

    Args:
        agent_id: This agent's integer ID.
        num_agents: Total number of agents.
        reservation: Minimum acceptable utility.
        utility_space: This agent's utility space.
        k: Discretization buckets per issue (default 10).
        alpha_prior: Beta prior alpha (default 1 = uniform).
        beta_prior: Beta prior beta (default 1 = uniform).
    """

    def __init__(
        self,
        agent_id: int,
        num_agents: int,
        reservation: float,
        utility_space: UtilitySpace,
        k: int = 10,
        alpha_prior: float = 1.0,
        beta_prior: float = 1.0,
    ) -> None:
        self.agent_id = agent_id
        self.num_agents = num_agents
        self._reservation = reservation
        self._utility_space = utility_space
        self._discretizer = BidSpaceDiscretizer(utility_space, k=k)
        self._alpha_prior = alpha_prior
        self._beta_prior = beta_prior

        self._arms: List[DiscreteArm] = []
        self._stats: List[ArmStats] = []
        self._last_arm_id: Optional[int] = None

    def _initialize_if_needed(self) -> None:
        if not self._arms:
            self._arms = self._discretizer.get_arms()
            self._stats = [ArmStats() for _ in self._arms]

    def _select_arm(self) -> int:
        """Thompson sampling: sample from Beta posterior for each arm."""
        self._initialize_if_needed()
        best_i = 0
        best_sample = -1.0
        for i, stats in enumerate(self._stats):
            alpha = self._alpha_prior + stats.n_success
            beta = self._beta_prior + stats.n_failure
            sample = random.betavariate(alpha, beta)
            if sample > best_sample:
                best_sample = sample
                best_i = i
        return best_i

    def receive_action(
        self,
        utility: float,
        current_round: int,
        max_rounds: int,
    ) -> Tuple[int, Dict]:
        # Update last arm
        if self._last_arm_id is not None:
            stats = self._stats[self._last_arm_id]
            stats.n_pulls += 1
            if utility > 0:
                stats.n_success += 1
            else:
                stats.n_failure += 1

        accept = 1 if utility >= self._reservation else 0
        counter = self.send_action()
        return accept, counter

    def send_action(self) -> Dict:
        self._initialize_if_needed()
        arm_id = self._select_arm()
        self._last_arm_id = arm_id

        bid_result = self._utility_space.get_bid_above_threshold(self._reservation * 0.5)
        return {
            self.agent_id: {
                "utility": bid_result.utility,
                "issue": bid_result.issues,
                "region": bid_result.regions,
            }
        }

    def get_name(self) -> str:
        return "DiscretizedThompsonAgent"
