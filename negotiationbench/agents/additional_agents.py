"""
Additional agents for NegotiationBench.

UCBExpandAgent:      UCB-based expansion policy (learning baseline)
AckWeightedAgent:    Opponent-aware expansion policy (opponent-conditioned baseline)
"""

import math, numpy as np
from negotiationbench.agents.ecb_agent import ECBAgent
from negotiationbench.core.action import Expand


class UCBExpandAgent(ECBAgent):
    """
    UCB-Expand: treats each latent issue as a bandit arm.

    Reward model per arm d:
        r(d) = acked_bonus - expansion_cost - lambda  if acknowledged
               -expansion_cost - lambda               if rejected

    Selects arm via UCB1: score(d) = mu_hat(d) + C * sqrt(log(t) / n(d))
    Falls back to random selection for un-tried arms.
    """

    def __init__(self, *args, ucb_c: float = 1.0, round_penalty: float = 0.05,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self._ucb_c = ucb_c
        self._lambda = round_penalty   # round consumption penalty
        self._mu_hat: dict = {}        # arm -> mean reward
        self._n_arm:  dict = {}        # arm -> pull count
        self._last_expand_issue = None

    def _consider_expansion(self, state, time_remaining):
        remaining = [i for i in self._bonus_params._table
                     if i not in self._expanded_issues]
        if not remaining:
            return None

        t = max(state.current_round, 1)

        # UCB score for each arm
        best_issue, best_score = None, -1e9
        for iid in remaining:
            n = self._n_arm.get(iid, 0)
            mu = self._mu_hat.get(iid, 0.0)
            if n == 0:
                # untried arm: optimistic initialisation
                score = 1e9
            else:
                score = mu + self._ucb_c * math.sqrt(math.log(t) / n)
            if score > best_score:
                best_score, best_issue = score, iid

        # Only expand if UCB score exceeds reservation threshold
        if best_score < -self._lambda:
            return None

        self._last_expand_issue = best_issue
        return Expand(issue_id=best_issue)

    def receive_action(self, action, state):
        super().receive_action(action, state)
        # Update UCB arm statistics after expansion response
        if self._last_expand_issue is not None:
            iid = self._last_expand_issue
            if iid in self._expanded_issues:
                # acknowledged: reward = bonus - cost - lambda
                cost = self._get_expansion_cost(iid)
                bonus = self._bonus_params.max_bonus(iid)
                r = bonus - cost - self._lambda
            else:
                # rejected
                cost = self._get_expansion_cost(iid)
                r = -cost - self._lambda
            n = self._n_arm.get(iid, 0)
            mu = self._mu_hat.get(iid, 0.0)
            self._mu_hat[iid] = (mu * n + r) / (n + 1)
            self._n_arm[iid] = n + 1
            self._last_expand_issue = None

    def _get_expansion_cost(self, iid):
        for issue in self._utility_space._issues if hasattr(
                self._utility_space, '_issues') else []:
            if getattr(issue, 'issue_id', None) == iid:
                return getattr(issue, 'expansion_cost', 1.0)
        return 1.0


class AckWeightedAgent(ECBAgent):
    """
    Ack-Weighted: opponent-aware expansion policy.

    Scores each latent issue by expected net value:
        score(d) = p_ack_hat(d) * max_v g_A(d,v) - expansion_cost(d)

    p_ack_hat(d) is estimated from online ack/reject history,
    initialised from the cost/bonus ratio (T10-style prior).
    """

    def __init__(self, *args, prior_strength: float = 2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self._prior = prior_strength   # pseudo-counts for Beta prior
        self._ack_count:  dict = {}    # issue -> #acks
        self._try_count:  dict = {}    # issue -> #tries
        self._last_expand_issue = None

    def _p_ack_hat(self, iid, cost):
        a = self._ack_count.get(iid, 0) + self._prior * 0.5
        b = (self._try_count.get(iid, 0)
             - self._ack_count.get(iid, 0)
             + self._prior * 0.5)
        return a / (a + b)

    def _consider_expansion(self, state, time_remaining):
        remaining = [i for i in self._bonus_params._table
                     if i not in self._expanded_issues]
        if not remaining:
            return None

        best_issue, best_score = None, -1e9
        for iid in remaining:
            bonus = self._bonus_params.max_bonus(iid)
            cost = self._get_expansion_cost(iid)
            p = self._p_ack_hat(iid, cost)
            score = p * bonus - cost
            if score > best_score:
                best_score, best_issue = score, iid

        if best_issue is None or best_score < 0:
            return None

        self._last_expand_issue = best_issue
        self._try_count[best_issue] = self._try_count.get(best_issue, 0) + 1
        return Expand(issue_id=best_issue)

    def receive_action(self, action, state):
        super().receive_action(action, state)
        if self._last_expand_issue is not None:
            iid = self._last_expand_issue
            if iid in self._expanded_issues:
                self._ack_count[iid] = self._ack_count.get(iid, 0) + 1
            self._last_expand_issue = None

    def _get_expansion_cost(self, iid):
        for issue in self._utility_space._issues if hasattr(
                self._utility_space, '_issues') else []:
            if getattr(issue, 'issue_id', None) == iid:
                return getattr(issue, 'expansion_cost', 1.0)
        return 1.0

class NashSeekingExpandAgent:
    """
    Wrapper adapting NashSeekingAgent to GenerativeNegotiationProtocol.

    Proposes bids maximising estimated Nash product:
        N(b) = (u_self(b) - d_self) x (u_opp_est - d_opp)

    Never issues Expand (CSDR = 0 by construction).
    Serves as Tier 1 opponent-aware baseline.
    """

    def __init__(self, agent_id, utility_space, reservation=0.3, **kwargs):
        from negotiationbench.agents.strategy_agents import NashSeekingAgent
        from negotiationbench.core.generative_protocol import AbstractGenerativeAgent
        self.agent_id = agent_id
        self._utility_space = utility_space
        self._reservation = reservation
        self._inner = NashSeekingAgent(
            agent_id=agent_id,
            num_agents=2,
            reservation_values={agent_id: reservation},
            utility_space=utility_space,
            num_candidates=100,
        )
        self._last_bid_util = 0.0

    def get_name(self):
        return "Nash-seeking"

    # -- AbstractGenerativeAgent interface --------------------------

    def receive_start(self, state):
        pass

    def send_action(self, state):
        from negotiationbench.core.action import Propose, Accept
        # Accept if opponent last bid is good enough
        if self._last_bid_util >= self._reservation:
            return Accept()
        best_bid = self._inner._find_nash_bid()
        n = self._utility_space.num_issues
        issues = list(best_bid.issues) if best_bid.issues else [0.0] * n
        if len(issues) < n:
            issues = issues + [0.0] * (n - len(issues))
        regions = [[v, v] for v in issues[:n]]
        bid_data = {self.agent_id: {
            "utility": best_bid.utility,
            "issue": issues[:n],
            "region": regions,
        }}
        return Propose(bid=bid_data)

    def receive_action(self, action, state):
        from negotiationbench.core.action import Propose
        if not isinstance(action, Propose):
            return
        for aid, info in action.bid.items():
            if aid == self.agent_id or not isinstance(info, dict):
                continue
            regions = info.get("region", [])
            if regions:
                values = []
                for r in regions:
                    if isinstance(r, (list, tuple)) and len(r) >= 2:
                        values.append((float(r[0]) + float(r[1])) / 2)
                    else:
                        values.append(float(r))
                n = self._utility_space.num_issues
                if len(values) < n:
                    values = values + [0.0] * (n - len(values))
                util = self._utility_space.evaluate([float(v) for v in values[:n]])
                self._last_bid_util = util
                from negotiationbench.core.utility_space import BidResult
                br = BidResult(agent_id=self.agent_id, utility=util, issues=values[:n], regions=[])
                self._inner.receive_bid(br, util)

    def send_expansion_response(self, proposal):
        from negotiationbench.core.action import AcknowledgeExpansion
        return AcknowledgeExpansion(proposal.issue_id)

    def on_space_expanded(self, issue):
        pass

    def receive_end(self, outcome):
        pass
