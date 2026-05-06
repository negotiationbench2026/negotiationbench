"""
Run NegotiationBench evaluations.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --instances data/instances --output data/results
    python scripts/run_eval.py --agents T2 T5 ECB --domains river_valley
    python scripts/run_eval.py --cs-levels medium --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from negotiationbench.core.instance import NegotiationInstance
from negotiationbench.core.generative_protocol import AbstractGenerativeAgent
from negotiationbench.core.json_utility_space import generate_utility_space_json, utility_space_from_dict, compute_fixed_max_utility
from negotiationbench.domains import DOMAINS
from negotiationbench.eval.runner import AgentConfig, EvaluationRunner
from negotiationbench.eval.leaderboard import Leaderboard


DEFAULT_INSTANCES = Path("data/instances")
DEFAULT_OUTPUT    = Path("data/results")
DEFAULT_MAX_ROUNDS = 100
DEFAULT_CS_LEVELS  = ["low", "medium", "high"]
DEFAULT_SEEDS      = [0, 1, 2, 3, 4]
AVAILABLE_AGENTS   = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "ECB", "ECB-eager", "ECB-late", "ECB-random", "UCB-expand", "Ack-weighted", "Nash-seeking"]


# ------------------------------------------------------------------
# Proper negotiating opponent with DomainUtilitySpace
# ------------------------------------------------------------------

def _make_negotiating_opponent(
    agent_id: int,
    instance: NegotiationInstance,
    opponent_type: str = "T6",
):
    """Create an opponent that evaluates bids using its own utility function."""
    from negotiationbench.core.action import Accept, Propose
    from negotiationbench.core.action import AcknowledgeExpansion, RejectExpansion
    from negotiationbench.core.action import NegotiationOutcome
    from negotiationbench.core.generative_protocol import NegotiationState
    from negotiationbench.core.latent_space import ExpansionProposal, Issue

    # Use stored utility_space_data for full reproducibility
    # Fall back to generation if not stored (legacy instances)
    if instance.utility_space_data:
        _us_data = instance.utility_space_data
    else:
        _us_data = generate_utility_space_json(
            num_issues=len(instance.realized_issues),
            num_agents=2,
            value_number=10,
            generation_type=1,
            seed=instance.seed + 50 + agent_id,
        )
    _agent_idx = min(agent_id, len(_us_data["agents"])-1)
    us = utility_space_from_dict(_us_data, _agent_idx)
    us._fixed_max_utility = _compute_fixed_max(us, instance, agent_id)
    _dr_ratio = us._profile.max_utility / us._fixed_max_utility if us._fixed_max_utility else 1.0
    reservation = 0.40 * _dr_ratio

    class NegotiatingOpponent(AbstractGenerativeAgent):
        def __init__(self):
            self._us = us
            self._round = 0
            self._reservation = reservation
            self._last_received_util = 0.0
            self._type = opponent_type.upper()

        def _get_threshold(self, t, T):
            ratio = t / max(T, 1)
            # β scales with T: β = max(2, 8 × T/100)
            # ensures concession speed is appropriate for any T
            beta_boulware = max(2.0, 8.0 * T / 100)
            beta_conceder = max(0.1, 0.2 * T / 100)
            beta_default  = max(2.0, 4.0 * T / 100)
            if self._type in ("T2",):     # Boulware
                return 1.0 - (1.0 - self._reservation) * ratio ** beta_boulware
            elif self._type in ("T3",):   # Conceder
                return 1.0 - (1.0 - self._reservation) * ratio ** beta_conceder
            elif self._type in ("T6", "T7", "T1", "T4", "T5", "T8"):
                return 1.0 - (1.0 - self._reservation) * ratio ** beta_default
            return 1.0 - (1.0 - self._reservation) * ratio ** beta_default

        def receive_start(self, state): pass

        def send_action(self, state):
            self._round += 1
            t, T = state.current_round, state.max_rounds
            threshold = self._get_threshold(t, T)
            # Accept if received utility (from OUR perspective) >= threshold
            if self._last_received_util >= threshold:
                return Accept()
            # Propose a bid at our current target utility
            bid_result = self._us.get_bid_at_utility(threshold)
            return Propose(bid={
                agent_id: {
                    "utility": bid_result.utility,
                    "issue":   bid_result.issues,
                    "region":  bid_result.regions,
                }
            })

        def receive_action(self, action, state):
            if not hasattr(action, "bid"):
                return
            # Evaluate received bid using OUR utility function
            for aid, info in action.bid.items():
                if aid == agent_id or not isinstance(info, dict):
                    continue
                regions = info.get("region", [])
                if regions:
                    values = []
                    for r in regions:
                        if isinstance(r, (list, tuple)) and len(r) >= 2:
                            values.append((float(r[0]) + float(r[1])) / 2)
                        else:
                            values.append(float(r))
                    n = self._us.num_issues
                    if len(values) < n:
                        values = values + [0.0] * (n - len(values))
                    self._last_received_util = self._us.evaluate(
                        [float(v) for v in values[:n]])
                else:
                    self._last_received_util = 0.0

        def send_expansion_response(self, proposal):
            if self._type == "T7":
                return RejectExpansion(proposal.issue_id)
            return AcknowledgeExpansion(proposal.issue_id)

        def on_space_expanded(self, issue): pass
        def receive_end(self, outcome): pass

    return NegotiatingOpponent()


# ------------------------------------------------------------------
# Agent factories
# ------------------------------------------------------------------

def _compute_fixed_max(
    us: "JsonConstraintUtilitySpace",
    instance: "NegotiationInstance",
    agent_id: int,
) -> float:
    """
    Compute the fixed normalization denominator at t=0.

    = max_DR_utility + max_all_DL_bonus

    This denominator is fixed for the lifetime of the negotiation,
    so adding latent issues never changes the scale of existing bids.
    """
    max_dr = us._profile.max_utility

    # Sum max possible bonus for ALL latent issues (not just expanded ones)
    max_dl = 0.0
    for issue in instance.latent_issues:
        bf_dict = instance.agent_bonuses.get(agent_id, {})
        if issue.issue_id in bf_dict:
            bf = bf_dict[issue.issue_id]
            try:
                if bf.issue_type == "binary":
                    max_b = max(float(v) for v in bf.params.values())
                elif bf.issue_type == "continuous":
                    alpha = abs(float(bf.params.get("alpha", 0)))
                    max_b = alpha
                else:
                    vals = [float(v) for k, v in bf.params.items()
                            if isinstance(v, (int, float))]
                    max_b = max(vals) if vals else 0.0
            except Exception:
                max_b = 0.0

            # Scale to constraint units (same as expander)
            n = len(us._profile.constraints)
            avg = max_dr / n if n > 0 else 200.0
            B_MAX = 20.0
            max_dl += avg * min(max_b / B_MAX, 1.0)

    return max_dr + max_dl



def build_tier1_factory(opponent_type: str, reservation: float = 0.3):
    def factory(agent_id: int, instance: NegotiationInstance) -> AbstractGenerativeAgent:
        return _make_negotiating_opponent(agent_id, instance, opponent_type)
    return factory


def build_ecb_factory(reservation: float = 0.3):
    def factory(agent_id: int, instance: NegotiationInstance) -> AbstractGenerativeAgent:
        from negotiationbench.agents.ecb_agent import ECBAgent
        from negotiationbench.agents.legacy_adapter import BonusParams

        bonuses = instance.agent_bonuses.get(agent_id, {})
        bonus_table = {}
        for issue_id, bf in bonuses.items():
            if bf.issue_type == "binary":
                bonus_table[issue_id] = {v: bf.evaluate(v) for v in bf.params}
            elif bf.issue_type == "discrete":
                bonus_table[issue_id] = {v: bf.evaluate(v) for v in bf.params}
            elif bf.issue_type == "continuous":
                v_min = float(bf.params.get("v_min", 0.0))
                v_max = float(bf.params.get("v_max", 1.0))
                bonus_table[issue_id] = {
                    v_min: bf.evaluate(v_min),
                    v_max: bf.evaluate(v_max),
                    (v_min + v_max) / 2: bf.evaluate((v_min + v_max) / 2),
                }

        bp = BonusParams(bonus_table)
        # Use stored utility_space_data for full reproducibility
        if instance.utility_space_data:
            _us_data = instance.utility_space_data
        else:
            _us_data = generate_utility_space_json(
                num_issues=len(instance.realized_issues),
                num_agents=2,
                value_number=10,
                generation_type=1,
                seed=instance.seed + agent_id,
            )
        _agent_idx = min(agent_id, len(_us_data["agents"])-1)
        us = utility_space_from_dict(_us_data, _agent_idx)
        us._fixed_max_utility = _compute_fixed_max(us, instance, agent_id)
        _dr_ratio = us._profile.max_utility / us._fixed_max_utility if us._fixed_max_utility else 1.0
        _ecb_reservation = reservation * _dr_ratio
        # Set fixed normalisation denominator (t=0, never changes)
        _bonuses = instance.agent_bonuses.get(agent_id, {})

        return ECBAgent(
            agent_id=agent_id,
            num_agents=2,
            reservation=_ecb_reservation,
            utility_space=us,
            bonus_params=bp,
        )
    return factory


def build_agent_configs(agent_names: list) -> list[AgentConfig]:
    configs = []
    for name in agent_names:
        if name.upper() == "ECB":
            configs.append(AgentConfig(
                name="ECB",
                factory=build_ecb_factory(),
                reservation_values={0: 0.1, 1: 0.1},
            ))
        elif name.lower() in ("ecb-eager", "ecb-greedy"):
            configs.append(AgentConfig(
                name="ECB-eager",
                factory=_build_ecb_variant_factory("greedy"),
                reservation_values={0: 0.1, 1: 0.1},
            ))
        elif name.lower() == "ucb-expand":
            configs.append(AgentConfig(
                name="UCB-Expand",
                factory=_build_ecb_variant_factory("ucb"),
                reservation_values={0: 0.1, 1: 0.1},
            ))
        elif name.lower() == "ack-weighted":
            configs.append(AgentConfig(
                name="Ack-Weighted",
                factory=_build_ecb_variant_factory("ack"),
                reservation_values={0: 0.1, 1: 0.1},
            ))
        elif name.lower() == "ecb-late":
            configs.append(AgentConfig(
                name="ECB-late",
                factory=_build_ecb_variant_factory("late"),
                reservation_values={0: 0.1, 1: 0.1},
            ))
        elif name.lower() == "ecb-random":
            configs.append(AgentConfig(
                name="ECB-random",
                factory=_build_ecb_variant_factory("random"),
                reservation_values={0: 0.1, 1: 0.1},
            ))
        elif name.lower() == "nash-seeking":
            configs.append(AgentConfig(
                name="Nash-seeking",
                factory=_build_nash_factory(),
                reservation_values={0: 0.1, 1: 0.1},
            ))
        else:
            configs.append(AgentConfig(
                name=name.upper(),
                factory=build_tier1_factory(name.upper()),
                reservation_values={0: 0.1, 1: 0.1},
            ))
    return configs


def _build_ecb_variant_factory(variant: str, reservation: float = 0.3):
    """Build factory for ECB variants (greedy / late / random)."""
    def factory(agent_id: int, instance: NegotiationInstance) -> AbstractGenerativeAgent:
        from negotiationbench.agents.ecb_agent import (
            ECBEagerAgent, ECBLateAgent, ECBRandomAgent
        )
        from negotiationbench.agents.legacy_adapter import BonusParams

        bonuses = instance.agent_bonuses.get(agent_id, {})
        bonus_table = {}
        for issue_id, bf in bonuses.items():
            if bf.issue_type == "binary":
                bonus_table[issue_id] = {v: bf.evaluate(v) for v in bf.params}
            elif bf.issue_type == "discrete":
                bonus_table[issue_id] = {v: bf.evaluate(v) for v in bf.params}
            elif bf.issue_type == "continuous":
                v_min = float(bf.params.get("v_min", 0.0))
                v_max = float(bf.params.get("v_max", 1.0))
                bonus_table[issue_id] = {
                    v_min: bf.evaluate(v_min),
                    v_max: bf.evaluate(v_max),
                    (v_min + v_max) / 2: bf.evaluate((v_min + v_max) / 2),
                }
        bp = BonusParams(bonus_table)
        if instance.utility_space_data:
            _us_data = instance.utility_space_data
        else:
            _us_data = generate_utility_space_json(
                num_issues=len(instance.realized_issues),
                num_agents=2, value_number=10,
                generation_type=1, seed=instance.seed + agent_id,
            )
        _agent_idx = min(agent_id, len(_us_data["agents"])-1)
        us = utility_space_from_dict(_us_data, _agent_idx)
        us._fixed_max_utility = _compute_fixed_max(us, instance, agent_id)
        _dr_ratio = us._profile.max_utility / us._fixed_max_utility if us._fixed_max_utility else 1.0
        _ecb_reservation = reservation * _dr_ratio
        # Set fixed normalisation denominator (t=0, never changes)
        _bonuses = instance.agent_bonuses.get(agent_id, {})

        from negotiationbench.agents.additional_agents import UCBExpandAgent, AckWeightedAgent
        cls_map = {"greedy": ECBEagerAgent, "late": ECBLateAgent, "random": ECBRandomAgent,
                   "ucb": UCBExpandAgent, "ack": AckWeightedAgent}
        cls = cls_map[variant]
        return cls(
            agent_id=agent_id, num_agents=2,
            reservation=reservation, utility_space=us, bonus_params=bp,
        )
    return factory


def _build_nash_factory(reservation: float = 0.3):
    """Factory for NashSeekingAgent (uses real Nash product maximization)."""
    def factory(agent_id: int, instance: NegotiationInstance):
        from negotiationbench.core.json_utility_space import (
            utility_space_from_dict, generate_utility_space_json
        )
        if instance.utility_space_data:
            _us_data = instance.utility_space_data
        else:
            _us_data = generate_utility_space_json(
                num_issues=len(instance.realized_issues), num_agents=2,
                value_number=10, generation_type=1,
                seed=instance.seed + agent_id,
            )
        _agent_idx = min(agent_id, len(_us_data["agents"])-1)
        us = utility_space_from_dict(_us_data, _agent_idx)
        us._fixed_max_utility = _compute_fixed_max(us, instance, agent_id)
        _dr_ratio = us._profile.max_utility / us._fixed_max_utility if us._fixed_max_utility else 1.0
        _res = reservation * _dr_ratio
        from negotiationbench.agents.additional_agents import NashSeekingExpandAgent
        return NashSeekingExpandAgent(
            agent_id=agent_id,
            utility_space=us,
            reservation=_res,
        )
    return factory


def build_opponent_factory(opponent_type: str = "T6"):
    def factory(agent_id: int, instance: NegotiationInstance) -> AbstractGenerativeAgent:
        return _make_negotiating_opponent(agent_id, instance, opponent_type)
    return factory


# ------------------------------------------------------------------
# Instance loader
# ------------------------------------------------------------------

def load_instances(instance_dir, domains, cs_levels, seeds):
    instances = []
    for domain in domains:
        domain_dir = instance_dir / domain
        if not domain_dir.exists():
            print(f"[WARN] {domain_dir} not found, skipping.")
            continue
        for cs_level in cs_levels:
            for seed in seeds:
                path = domain_dir / f"{cs_level}_seed{seed}.json"
                if not path.exists():
                    print(f"[WARN] {path} not found, skipping.")
                    continue
                try:
                    instances.append(NegotiationInstance.load(path))
                except Exception as e:
                    print(f"[WARN] Failed to load {path}: {e}")
    return instances


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run NegotiationBench evaluations")
    parser.add_argument("--instances", type=Path, default=DEFAULT_INSTANCES)
    parser.add_argument("--output",    type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--agents",    nargs="+", default=AVAILABLE_AGENTS)
    parser.add_argument("--domains",   nargs="+", default=list(DOMAINS.keys()))
    parser.add_argument("--cs-levels", nargs="+", default=DEFAULT_CS_LEVELS, dest="cs_levels")
    parser.add_argument("--seeds",     nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--opponent",  default="T6")
    parser.add_argument("--max-rounds",type=int, default=DEFAULT_MAX_ROUNDS)
    parser.add_argument("--verbose",   action="store_true", default=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    instances = load_instances(args.instances, args.domains, args.cs_levels, args.seeds)
    if not instances:
        print("No instances found. Run generate_instances.py first.")
        sys.exit(1)
    print(f"Loaded {len(instances)} instances")

    agent_configs = build_agent_configs(args.agents)
    print(f"Evaluating agents: {[c.name for c in agent_configs]}")
    print(f"Opponent: {args.opponent}\n")

    opp_factory = build_opponent_factory(args.opponent)
    runner = EvaluationRunner(
        instances=instances,
        agent_configs=agent_configs,
        opponent_factory=opp_factory,
        max_rounds=args.max_rounds,
        verbose=args.verbose,
    )
    results = runner.run_all()

    lb = Leaderboard(results)
    print()
    lb.print_table()

    lb.save_csv(args.output / "leaderboard.csv")
    lb.save_json(args.output / "leaderboard.json")
    lb.save_all_metrics_json(args.output / "all_metrics.json", results)
    lb.save_run_logs(args.output / "run_logs.json", results)

    n_ok   = sum(1 for r in results if r.success)
    n_fail = sum(1 for r in results if not r.success)
    print(f"\nResults: {n_ok} OK, {n_fail} failed → {args.output}")


if __name__ == "__main__":
    main()


def _build_bonus_params_from_instance(bonuses):
    from negotiationbench.agents.legacy_adapter import BonusParams
    bonus_table = {}
    for iid, bf in bonuses.items():
        if bf.issue_type == 'binary':
            bonus_table[iid] = {v: bf.evaluate(v) for v in bf.params
                                if isinstance(v, (int, float))}
        elif bf.issue_type == 'continuous':
            vmin = float(bf.params.get('v_min', 0.0))
            vmax = float(bf.params.get('v_max', 1.0))
            bonus_table[iid] = {vmin: bf.evaluate(vmin), vmax: bf.evaluate(vmax),
                                 (vmin+vmax)/2: bf.evaluate((vmin+vmax)/2)}
        else:
            bonus_table[iid] = {v: bf.evaluate(v) for v in bf.params
                                if isinstance(v, (int, float, str))
                                and str(v) not in ('alpha','v_min','v_max')}
    return BonusParams(bonus_table)


def build_ucb_factory():
    from negotiationbench.agents.legacy_adapter import BonusParams
    def factory(agent_id, instance):
        from negotiationbench.agents.ucb_ack_agents import UCBExpandAgent
        bonuses = instance.agent_bonuses.get(agent_id, {})
        bp = _build_bonus_params_from_instance(bonuses)
        _us_data = instance.utility_space_data or generate_utility_space_json(
            num_issues=len(instance.realized_issues), num_agents=2,
            value_number=10, generation_type=1, seed=instance.seed + agent_id)
        us = utility_space_from_dict(_us_data, min(agent_id, len(_us_data["agents"])-1))
        us._fixed_max_utility = _compute_fixed_max(us, instance, agent_id)
        dr_ratio = us._profile.max_utility / us._fixed_max_utility if us._fixed_max_utility else 1.0
        return UCBExpandAgent(agent_id=agent_id, num_agents=2,
                              reservation=0.4 * dr_ratio,
                              utility_space=us, bonus_params=bp)
    return factory


def build_ack_weighted_factory():
    from negotiationbench.agents.legacy_adapter import BonusParams
    def factory(agent_id, instance):
        from negotiationbench.agents.ucb_ack_agents import AckWeightedAgent
        bonuses = instance.agent_bonuses.get(agent_id, {})
        bp = _build_bonus_params_from_instance(bonuses)
        _us_data = instance.utility_space_data or generate_utility_space_json(
            num_issues=len(instance.realized_issues), num_agents=2,
            value_number=10, generation_type=1, seed=instance.seed + agent_id)
        us = utility_space_from_dict(_us_data, min(agent_id, len(_us_data["agents"])-1))
        us._fixed_max_utility = _compute_fixed_max(us, instance, agent_id)
        dr_ratio = us._profile.max_utility / us._fixed_max_utility if us._fixed_max_utility else 1.0
        return AckWeightedAgent(agent_id=agent_id, num_agents=2,
                                reservation=0.4 * dr_ratio,
                                utility_space=us, bonus_params=bp)
    return factory


def build_stochastic_factory():
    def factory(agent_id, instance):
        from negotiationbench.domains.opponent_library import StochasticAcceptor
        bonuses = instance.agent_bonuses.get(agent_id, {})
        bp = _build_bonus_params_from_instance(bonuses)
        return StochasticAcceptor(agent_id=agent_id, bonus_params=bp,
                                  reservation=0.3, steepness=2.0)
    return factory
