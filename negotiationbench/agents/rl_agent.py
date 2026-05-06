"""
REINFORCE agent (expand-only policy learning)

State space:
  - remaining round ratio t/T
  - bonus/B_max per latent issue (normalized)
  - cost/B_max per latent issue (normalized)
  - ack rate per latent issue (from response history)

Action space:
  - [0] = no expansion (bid only)
  - [i] = expand latent issue i

Algorithm:
  - REINFORCE (no external dependencies)
  - bidding fixed to Boulware heuristic
"""

import numpy as np
from negotiationbench.core.action import Accept, Propose, Expand
from negotiationbench.core.json_utility_space import utility_space_from_dict


class ReinforceExpandAgent:
    """Agent that learns only expansion decisions via REINFORCE."""

    def __init__(self, agent_id: int, instance, fixed_max_utility: float,
                 lr: float = 0.01, gamma: float = 0.99,
                 weights: np.ndarray = None):
        self._agent_id = agent_id
        self._instance = instance
        self._fixed_max = fixed_max_utility

        us_data = instance.utility_space_data
        self._us = utility_space_from_dict(us_data, agent_id)
        self._us._fixed_max_utility = fixed_max_utility
        dr_ratio = self._us._profile.max_utility / fixed_max_utility
        self._reservation = 0.40 * dr_ratio

        self._lr = lr
        self._gamma = gamma
        self._latent = [i for i in instance.latent_issues]
        self._k = 5  # history of last k rounds
        n_actions = len(self._latent) + 1  # 0=bid, 1..N=expand issue i-1

        # state dim: t/T + k(history) + bonus/B_max×N + cost/B_max×N + ack_rate×N
        n_state = 1 + self._k + len(self._latent) * 3
        if weights is None:
            self._w = np.zeros((n_state, n_actions))
        else:
            self._w = weights.copy()

        # episode buffer
        self._states: list = []
        self._actions: list = []
        self._rewards: list = []

        self._expanded = set()
        self._ack_counts = {i.issue_id: [0, 0] for i in self._latent}  # [ack, total]
        self._last_received = 0.0
        self._B_max = self._compute_b_max()
        self._recent_hist: list = []  # recent k rounds of ack/reject history

    def _compute_b_max(self) -> float:
        bonuses = self._instance.agent_bonuses.get(self._agent_id, {})
        vals = []
        for iss in self._latent:
            bf = bonuses.get(iss.issue_id)
            if bf:
                try:
                    v = max(bf.evaluate(p) for p in bf.params
                            if isinstance(p, (int, float)))
                    vals.append(v)
                except Exception:
                    pass
        return max(vals) if vals else 1.0

    def _get_state(self, t: int, T: int) -> np.ndarray:
        bonuses = self._instance.agent_bonuses.get(self._agent_id, {})
        # append recent k rounds of ack/reject history to state
        hist = self._recent_hist[-self._k:]
        hist_padded = [0.0] * (self._k - len(hist)) + [float(x) for x in hist]
        state = [t / T] + hist_padded
        for iss in self._latent:
            bf = bonuses.get(iss.issue_id)
            try:
                b = max(bf.evaluate(p) for p in bf.params
                        if isinstance(p, (int, float))) if bf else 0.0
            except Exception:
                b = 0.0
            c = iss.expansion_cost
            ack, total = self._ack_counts[iss.issue_id]
            rate = ack / total if total > 0 else 0.5
            state += [b / (self._B_max + 1e-8),
                      c / (self._B_max + 1e-8),
                      rate]
        return np.array(state, dtype=np.float32)

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def _policy(self, state: np.ndarray) -> np.ndarray:
        logits = state @ self._w
        # mask already expanded issues
        for i, iss in enumerate(self._latent):
            if iss.issue_id in self._expanded:
                logits[i + 1] = -1e9
        return self._softmax(logits)

    def get_name(self) -> str:
        return "RL-PPO (expand-only)"

    def receive_start(self, state):
        pass

    def receive_action(self, action, state):
        # record expansion reject in history
        if hasattr(action, 'rejected_issue_id'):
            self._recent_hist.append(0)
        if not hasattr(action, 'bid'):
            return
        for aid, info in action.bid.items():
            if aid == self._agent_id or not isinstance(info, dict):
                continue
            # use utility key directly (handles empty regions)
            if 'utility' in info and info['utility'] is not None:
                self._last_received = float(info['utility'])
                return
            # evaluate if region exists
            regions = info.get('region', [])
            if regions:
                vals = [(r[0] + r[1]) / 2 if isinstance(r, (list, tuple))
                        else float(r) for r in regions]
                n = self._us.num_issues
                if len(vals) < n:
                    vals += [0.0] * (n - len(vals))
                self._last_received = self._us.evaluate(
                    [float(v) for v in vals[:n]])

    def send_action(self, state):
        t, T = state.current_round, state.max_rounds
        # Accept
        beta = max(2.0, 8.0 * T / 100)
        thresh = 1.0 - (1.0 - self._reservation) * (t / T) ** beta
        if self._last_received >= thresh:
            self._rewards.append(0.0)
            return Accept()

        # Policy: expand or bid
        remaining = [i for i in self._latent
                     if i.issue_id not in self._expanded]
        if remaining and t < T * 0.8:
            s = self._get_state(t, T)
            probs = self._policy(s)
            action_idx = int(np.random.choice(len(probs), p=probs))

            self._states.append(s)
            self._actions.append(action_idx)
            self._rewards.append(0.0)  # intermediate reward = 0

            if action_idx > 0:
                iss = self._latent[action_idx - 1]
                if iss.issue_id not in self._expanded:
                    self._expanded.add(iss.issue_id)
                    return Expand(issue_id=iss.issue_id)

        # Bid
        bid = self._us.get_bid_at_utility(thresh)
        if bid:
            return Propose(bid={self._agent_id: {
                'utility': bid.utility,
                'issue': bid.issues,
                'region': bid.regions,
            }})
        return Propose(bid={self._agent_id: {
            'utility': self._reservation,
            'issue': [], 'region': []
        }})

    def send_expansion_response(self, proposal):
        from negotiationbench.core.action import AcknowledgeExpansion
        iid = proposal.issue_id
        self._ack_counts[iid][0] += 1
        self._ack_counts[iid][1] += 1
        self._recent_hist.append(1)  # ack
        return AcknowledgeExpansion(iid)

    def on_space_expanded(self, issue):
        pass

    def receive_end(self, outcome):
        # final reward
        if hasattr(outcome, 'sw') and outcome.sw is not None:
            final_r = float(outcome.sw)
        else:
            final_r = 0.0
        if self._rewards:
            self._rewards[-1] = final_r

    def update(self) -> float:
        """REINFORCE update. Returns loss."""
        if not self._states:
            return 0.0
        T = len(self._rewards)
        # discounted returns
        G = np.zeros(T)
        cumsum = 0.0
        for t in reversed(range(T)):
            cumsum = self._rewards[t] + self._gamma * cumsum
            G[t] = cumsum
        # baseline: subtract mean only if T > 1
        if T > 1:
            G -= G.mean()
        # policy gradient
        loss = 0.0
        for i, (s, a, g) in enumerate(zip(self._states, self._actions, G)):
            probs = self._policy(s)
            grad_log = -probs.copy()
            grad_log[a] += 1.0
            self._w += self._lr * g * np.outer(s, grad_log)
            loss -= np.log(probs[a] + 1e-8) * g
        # reset
        self._states.clear()
        self._actions.clear()
        self._rewards.clear()
        return float(loss) / T


class TrainedRLAgent:
    """Evaluation agent using trained weights (greedy policy)."""

    def __init__(self, agent_id: int, instance, fixed_max_utility: float,
                 weights: np.ndarray):
        self._base = ReinforceExpandAgent(
            agent_id, instance, fixed_max_utility, weights=weights)
        self._base._lr = 0.0  # no update during eval

    def get_name(self) -> str:
        return "RL-REINFORCE (expand-only)"

    def receive_start(self, state):
        self._base.receive_start(state)

    def receive_action(self, action, state):
        self._base.receive_action(action, state)

    def send_action(self, state):
        return self._base.send_action(state)

    def send_expansion_response(self, proposal):
        return self._base.send_expansion_response(proposal)

    def on_space_expanded(self, issue):
        self._base.on_space_expanded(issue)

    def receive_end(self, outcome):
        self._base.receive_end(outcome)
