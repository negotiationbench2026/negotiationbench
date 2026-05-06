"""
Stochastic acceptor opponent.

Acknowledges expansion proposals with probability:
    p_ack(d) = sigmoid((bonus - beta * B_max) / temperature)

This is a smooth version of T10: instead of a hard threshold,
acceptance probability decreases sigmoidally with cost relative to bonus.
"""

import math
from negotiationbench.domains.opponent_library import T10Rational
from negotiationbench.core.action import AcknowledgeExpansion, RejectExpansion
import random


class StochasticAcceptor(T10Rational):
    """
    Stochastic acceptor: probabilistic expansion acknowledgment.

    p_ack(d) = sigmoid((max_bonus(d) - beta * B_max) / tau)

    beta:  cost threshold relative to B_max  (default 0.5, same as T10)
    tau:   temperature controlling sharpness  (default 0.3 * B_max)
    """

    def __init__(self, *args, beta: float = 0.5, tau_fraction: float = 0.3,
                 seed: int = 42, **kwargs):
        super().__init__(*args, **kwargs)
        self._beta = beta
        self._tau_fraction = tau_fraction
        self._rng = random.Random(seed)

    def send_expansion_response(self, proposal):
        iid = proposal.issue_id
        max_b = self._bp.max_bonus(iid)
        cost_threshold = self._beta * self._b_max

        # Sigmoid probability
        tau = max(1e-6, self._tau_fraction * self._b_max)
        logit = (max_b - cost_threshold) / tau
        p_ack = 1.0 / (1.0 + math.exp(-logit))

        if self._rng.random() < p_ack:
            return AcknowledgeExpansion(iid)
        return RejectExpansion(iid)

    @property
    def _b_max(self):
        """Estimate B_max from seen bonus values."""
        if not hasattr(self, '_bp') or not self._bp._table:
            return 5.0
        vals = [self._bp.max_bonus(iid) for iid in self._bp._table]
        return max(vals) if vals else 5.0
