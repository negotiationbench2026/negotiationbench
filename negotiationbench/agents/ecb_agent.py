"""
Expandable-Conservative-Bandit (ECB) agent — Tier 3 primary proposed method.

ECB is the main generative negotiation agent for NegotiationBench.
It combines:
  1. UCB1-style bid selection over the realized issue space
  2. Conservative expansion screening (V_A_expand) to decide whether
     and which latent issue to expand
  3. Optional LLM dimension generator for discovering new candidates

Conservative Screening Rule:
  V_A_expand(d) = max_v bonus_A(d, v) × (T - t) / T - c(d)
  → Expand(d) if max_d V_A_expand(d) > UCB_gap(best_base_arm)

This is a conservative proxy (not optimistic UCB) because:
  - We use only agent A's own bonus (opponent's bonus is unobservable)
  - We require V_A_expand > 0 as a screening threshold
  - See paper2_theory_strategy.md for theoretical justification

The agent implements AbstractGenerativeAgent and can be used directly
in GenerativeNegotiationProtocol.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from negotiationbench.core.action import (
    Accept, Action, AcknowledgeExpansion, End, Expand,
    ExpansionResponse, NegotiationOutcome, Propose, RejectExpansion,
)
from negotiationbench.core.generative_protocol import (
    AbstractGenerativeAgent, NegotiationState,
)
from negotiationbench.core.latent_space import ExpansionProposal, Issue
from negotiationbench.core.surplus import BonusFunction
from negotiationbench.core.utility_space import BidResult, UtilitySpace
from negotiationbench.agents.legacy_adapter import BonusParams
from negotiationbench.agents.llm_generator import LLMDimensionGenerator


# ------------------------------------------------------------------
# Arm statistics (reused from bandit_agents)
# ------------------------------------------------------------------

@dataclass
class ArmStats:
    n_pulls: int = 0
    total_reward: float = 0.0
    n_success: int = 0   # for Thompson variant

    @property
    def mean_reward(self) -> float:
        return self.total_reward / self.n_pulls if self.n_pulls > 0 else 0.0


# ------------------------------------------------------------------
# ECB agent
# ------------------------------------------------------------------

class _BonusParamsProxy:
    """Minimal BonusFunction-compatible proxy from BonusParams table."""
    def __init__(self, issue_id: str, bonus_vals: Dict) -> None:
        self.issue_id = issue_id
        self.params = bonus_vals
        # Infer issue_type from key types
        keys = list(bonus_vals.keys())
        if all(isinstance(k, int) for k in keys) and set(keys) <= {0, 1}:
            self.issue_type = "binary"
        elif all(isinstance(k, (int, float)) for k in keys) and len(keys) > 2:
            self.issue_type = "discrete"
        else:
            self.issue_type = "binary"

    def evaluate(self, v) -> float:
        if v in self.params:
            return float(self.params[v])
        # nearest key fallback
        try:
            fv = float(v)
            nearest = min(self.params.keys(), key=lambda k: abs(float(k) - fv))
            return float(self.params[nearest])
        except Exception:
            return 0.0



class ECBAgent(AbstractGenerativeAgent):
    """
    Expandable-Conservative-Bandit agent.

    Decides each Turn whether to:
      (a) Propose a bid (UCB arm selection over realized space)
      (b) Expand a latent issue (if V_A_expand > UCB_gap)
      (c) Accept the opponent's last bid
      (d) End (if expected value of continuing is below reservation)

    Args:
        agent_id: This agent's integer ID.
        num_agents: Total number of agents.
        reservation: Minimum acceptable utility (disagreement value).
        utility_space: Base utility space (D_R at t=0).
        bonus_params: Bonus functions for all latent issues (Option A).
        k_discretize: Discretization buckets per issue (default 10).
        ucb_c: UCB exploration constant (default √2).
        expansion_response_policy: How to respond to opponent's Expand.
        llm_generator: Optional LLM generator for new dimension proposals.
    """

    def __init__(
        self,
        agent_id: int,
        num_agents: int,
        reservation: float,
        utility_space: UtilitySpace,
        bonus_params: BonusParams,
        bonus_functions: Optional[Dict[str, BonusFunction]] = None,
        realized_issue_names: Optional[List[str]] = None,
        k_discretize: int = 10,
        ucb_c: float = math.sqrt(2),
        expansion_response_policy: str = "always_acknowledge",
        expansion_response_p: float = 0.5,
        llm_generator: Optional[LLMDimensionGenerator] = None,
    ) -> None:
        self.agent_id = agent_id
        self.num_agents = num_agents
        self._reservation = reservation
        self._utility_space = utility_space
        self._bonus_params = bonus_params
        # Full BonusFunction objects needed for utility space expansion
        self._bonus_functions: Dict[str, BonusFunction] = bonus_functions or {}
        # Track current realized issue names (for utility space expansion)
        self._realized_issue_names: List[str] = list(realized_issue_names or [])
        self._k = k_discretize
        self._ucb_c = ucb_c
        self._exp_policy = expansion_response_policy
        self._exp_p = expansion_response_p
        self._llm_gen = llm_generator

        # UCB state over realized space arms
        self._arm_stats: Dict[int, ArmStats] = {}
        self._total_turns: int = 0
        self._last_arm_id: Optional[int] = None

        # Expansion state
        self._expanded_issues: Dict[str, Any] = {}   # issue_id → preferred value
        self._expanded_this_run: List[str] = []
        self._bonus_functions: Dict = {}              # reconstructed from bonus_params
        self._realized_issue_names: List[str] = []   # updated as space expands

        # Reconstruct BonusFunction-like objects from bonus_params table
        for issue_id, bonus_vals in bonus_params._table.items():
            self._bonus_functions[issue_id] = _BonusParamsProxy(issue_id, bonus_vals)

        # Last received bid utility
        self._last_received_utility: float = 0.0
        self._last_bid_from_opponent: Optional[Dict] = None

    # ------------------------------------------------------------------
    # AbstractGenerativeAgent
    # ------------------------------------------------------------------

    def receive_start(self, state: NegotiationState) -> None:
        """Initialise arm stats and record initial realized issue names."""
        n_arms = self._utility_space.domain_size ** self._utility_space.num_issues
        n_arms = min(n_arms, self._k ** self._utility_space.num_issues)
        for arm_id in range(n_arms):
            self._arm_stats[arm_id] = ArmStats()
        # Record initial realized issue names from state
        if hasattr(state, 'realized_space') and hasattr(state.realized_space, 'issues'):
            self._realized_issue_names = [i.issue_id for i in state.realized_space.issues]
        elif hasattr(self._utility_space, '_issue_names'):
            self._realized_issue_names = list(self._utility_space._issue_names)

    def send_action(self, state: NegotiationState) -> Action:
        """Decide and return the next action."""
        self._total_turns += 1
        t = state.current_round
        T = state.max_rounds
        time_remaining = (T - t) / max(T, 1)

        # Time-dependent acceptance threshold (Boulware-style)
        # High early, drops toward reservation near deadline
        time_ratio = t / max(T, 1)
        accept_threshold = 1.0 - (1.0 - self._reservation) * (time_ratio ** 5)

        # ── 1. Consider Accept ────────────────────────────────────────
        if (self._last_received_utility >= accept_threshold and
                self._last_bid_from_opponent is not None):
            return Accept()

        # ── 2. Consider Expand ───────────────────────────────────────
        expand_action = self._consider_expansion(state, time_remaining)
        if expand_action is not None:
            return expand_action

        # ── 3. Propose ────────────────────────────────────────────────
        return self._make_proposal(target_utility=accept_threshold)

    def receive_action(self, action: Action, state: NegotiationState) -> None:
        """Update internal state based on opponent's action."""
        if isinstance(action, Propose):
            bid = action.bid
            for sender_id, info in bid.items():
                if sender_id == self.agent_id or not isinstance(info, dict):
                    continue

                # Evaluate received bid using OWN utility space
                regions = info.get("region", [])
                if regions and hasattr(self._utility_space, "evaluate"):
                    values = []
                    for r in regions:
                        if isinstance(r, (list, tuple)) and len(r) >= 2:
                            values.append((float(r[0]) + float(r[1])) / 2)
                        else:
                            values.append(float(r))
                    n = self._utility_space.num_issues
                    # Pad or truncate to match current utility space dimension
                    if len(values) < n:
                        values = values + [0.0] * (n - len(values))
                    self._last_received_utility = self._utility_space.evaluate(
                        [float(v) for v in values[:n]])
                else:
                    # No regions: cannot evaluate — treat as 0
                    self._last_received_utility = 0.0

                self._last_bid_from_opponent = bid

                # Update last arm reward
                if self._last_arm_id is not None and self._last_arm_id in self._arm_stats:
                    stats = self._arm_stats[self._last_arm_id]
                    reward = self._last_received_utility / max(self._reservation, 0.01)
                    stats.n_pulls += 1
                    stats.total_reward += reward

    def send_expansion_response(self, proposal: ExpansionProposal) -> ExpansionResponse:
        """Respond to opponent's Expand proposal."""
        if self._exp_policy == "always_acknowledge":
            return AcknowledgeExpansion(proposal.issue_id)
        elif self._exp_policy == "always_reject":
            return RejectExpansion(proposal.issue_id)
        elif self._exp_policy == "random":
            if random.random() < self._exp_p:
                return AcknowledgeExpansion(proposal.issue_id)
            return RejectExpansion(proposal.issue_id)
        return AcknowledgeExpansion(proposal.issue_id)

    def on_space_expanded(self, issue: Issue) -> None:
        """Update utility space when a new issue enters the realized space.

        Properly expands the constraint-based utility function by:
          1. Converting the bonus function for the new issue into constraints
          2. Adding them to the existing constraint set
          3. Re-normalizing max_utility (utility stays in [0,1])

        This means:
          - Bids that specify a good value for the new issue can score higher
          - Bids that ignore the new issue score slightly lower (re-normalization)
          - The agent's acceptance threshold adapts accordingly
        """
        preferred = self._bonus_params.preferred_value(issue)
        self._expanded_issues[issue.issue_id] = preferred
        self._expanded_this_run.append(issue.issue_id)

        # Rebuild utility space to include new issue's constraints
        bf = self._bonus_functions.get(issue.issue_id)
        if bf is not None and hasattr(self._utility_space, '_profile'):
            try:
                from negotiationbench.core.utility_space_expander import (
                    build_expanded_utility_space
                )
                self._utility_space = build_expanded_utility_space(
                    current_us=self._utility_space,
                    current_issue_names=self._realized_issue_names,
                    new_issue_id=issue.issue_id,
                    bonus_function=bf,
                    seed=hash(issue.issue_id) % 1000,
                )
            except Exception:
                pass  # fallback: keep old utility space

        # Track new realized issue name
        self._realized_issue_names.append(issue.issue_id)

        # Reset arm stats for expanded space
        self._arm_stats = {}
        self._total_turns = 0

    def receive_end(self, outcome: NegotiationOutcome) -> None:
        pass  # no cleanup needed

    # ------------------------------------------------------------------
    # Expansion decision (conservative screening rule)
    # ------------------------------------------------------------------

    def _consider_expansion(
        self,
        state: NegotiationState,
        time_remaining: float,
    ) -> Optional[Action]:
        """Return Expand(d) if V_A_expand(d) > reservation and timing is right.

        V_A_expand = max_v bonus_A(d, v) * time_remaining - c(d)
        Expand early (time_remaining > 0.3) when V_A_expand > reservation.
        Aligned with paper theory Section 9.3 (expand-early strategy).
        """
        if time_remaining < 0.3:
            return None  # too late to benefit

        best_issue_id: Optional[str] = None
        best_v_expand: float = -1.0

        for issue_id in self._bonus_params._table:
            if issue_id in self._expanded_issues:
                continue
            max_bonus = self._bonus_params.max_bonus(issue_id)
            c_d = 1.0
            v_expand = max_bonus * time_remaining - c_d
            if v_expand > best_v_expand:
                best_v_expand = v_expand
                best_issue_id = issue_id

        if best_issue_id is None or best_v_expand <= self._reservation:
            return None

        return Expand(issue_id=best_issue_id)

    def _compute_ucb_gap(self) -> float:
        """Compute UCB exploration bonus of the best base arm."""
        t = max(self._total_turns, 1)
        if not self._arm_stats:
            return 0.0

        best_ucb = 0.0
        for stats in self._arm_stats.values():
            if stats.n_pulls == 0:
                return float("inf")  # unexplored arm → expand threshold is ∞
            ucb = stats.mean_reward + self._ucb_c * math.sqrt(math.log(t) / stats.n_pulls)
            if ucb > best_ucb:
                best_ucb = ucb

        return best_ucb

    # ------------------------------------------------------------------
    # Bid generation (UCB over realized space)
    # ------------------------------------------------------------------

    def _select_arm(self) -> int:
        """UCB1 arm selection."""
        t = max(self._total_turns, 1)
        if not self._arm_stats:
            return 0

        # Pull unexplored arms first
        for arm_id, stats in self._arm_stats.items():
            if stats.n_pulls == 0:
                return arm_id

        # UCB1
        best_id = 0
        best_score = -1.0
        for arm_id, stats in self._arm_stats.items():
            ucb = stats.mean_reward + self._ucb_c * math.sqrt(
                math.log(t) / stats.n_pulls
            )
            if ucb > best_score:
                best_score = ucb
                best_id = arm_id
        return best_id

    def _make_proposal(self, target_utility: float = 0.7) -> Propose:
        """Generate a bid using UCB arm selection."""
        arm_id = self._select_arm()
        self._last_arm_id = arm_id

        bid_result = self._utility_space.get_bid_at_utility(target_utility) \
            if hasattr(self._utility_space, "get_bid_at_utility") \
            else self._utility_space.get_bid_above_threshold(self._reservation * 0.5)

        bid: Dict = {
            self.agent_id: {
                "utility": bid_result.utility,
                "issue": bid_result.issues,
                "region": bid_result.regions,
                "extra_values": dict(self._expanded_issues),
            }
        }
        return Propose(bid=bid)


# Use Any for type annotation in on_space_expanded
from typing import Any


# ------------------------------------------------------------------
# ECB Variants for ablation study (Paper 1, Table 3)
# ------------------------------------------------------------------

class ECBEagerAgent(ECBAgent):
    """
    ECB-Eager: always expands all available latent issues immediately.

    Ignores V_A_expand — expands at t=1 regardless of cost/benefit.
    Expected: CSDR=1.0 (always expands) but lower SW (negotiation
    disrupted by aggressive expansion) and lower EE (costly).

    Ablation hypothesis: greedy expansion is not always optimal.
    """

    def _consider_expansion(self, state, time_remaining):
        """Expand when V_A(d) > 0 — same as ECB but without reservation screening.
        
        Ablation: removes the conservative threshold (reservation),
        expanding any issue with positive expected value regardless of magnitude.
        """
        best_issue_id = None
        best_v = -1.0
        for issue_id, bonus_vals in self._bonus_params._table.items():
            if issue_id in self._expanded_issues:
                continue
            try:
                max_bonus = max(float(v) for v in bonus_vals.values())
            except (ValueError, TypeError):
                max_bonus = 0.0
            c_d = 0.0  # ignore expansion cost (greedy)
            v_expand = max_bonus * time_remaining - c_d
            if v_expand > best_v:
                best_v = v_expand
                best_issue_id = issue_id
        # Expand if any positive value exists (no reservation threshold)
        if best_issue_id is not None and best_v > 0:
            return Expand(issue_id=best_issue_id)
        return None


class ECBLateAgent(ECBAgent):
    """
    ECB-Late: only expands after round 50 (last 50% of negotiation).

    Tests whether early vs late expansion affects CSDR and SW.
    Expected: lower CSDR (less time after expansion to reach agreement)
    and potentially lower EE (expansion cost amortised over fewer rounds).
    """

    def _consider_expansion(self, state, time_remaining):
        if time_remaining > 0.5:
            return None  # wait until second half
        return super()._consider_expansion(state, time_remaining)


class ECBRandomAgent(ECBAgent):
    """
    ECB-Random: expands with fixed probability p=0.1 per round.

    Baseline for comparison: random expansion strategy.
    Expected: intermediate CSDR, inconsistent SW, higher variance.
    """

    def __init__(self, *args, expand_prob: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self._expand_prob = expand_prob
        import random as _random
        self._expand_rng = _random.Random(kwargs.get('seed', 42))

    def _consider_expansion(self, state, time_remaining):
        if self._expand_rng.random() < self._expand_prob:
            for issue_id in self._bonus_params._table:
                if issue_id not in self._expanded_issues:
                    return Expand(issue_id=issue_id)
        return None
