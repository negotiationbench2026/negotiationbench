"""
RL agent training script.
Usage:
  python scripts/run_rl_train.py --opponent T10 --n_episodes 500 --output weights_t10.npy
"""
import argparse, json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from negotiationbench.core.instance_generator import InstanceGenerator
from negotiationbench.domains import DOMAINS
from negotiationbench.eval.runner import EvaluationRunner, AgentConfig
from negotiationbench.domains.opponent_library import OpponentLibrary
from negotiationbench.agents.rl_agent import ReinforceExpandAgent
from scripts.run_eval import _compute_fixed_max
from negotiationbench.core.json_utility_space import utility_space_from_dict


def make_instances(dl_size=9, seeds=5):
    instances = []
    for domain_name, mod in DOMAINS.items():
        gen = InstanceGenerator(domain_name,
            mod.create_realized_issues(),
            mod.create_latent_issues()[:dl_size],
            2, mod.sw_star_realized_estimate())
        for cs in ['low', 'medium', 'high']:
            for seed in range(seeds):
                instances.append(gen.generate(cs, seed))
    return instances


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opponent',    default='T10',
                        choices=['T6', 'T7', 'T10'])
    parser.add_argument('--n_episodes', type=int, default=300)
    parser.add_argument('--dl_size',    type=int, default=9)
    parser.add_argument('--max_rounds', type=int, default=30)
    parser.add_argument('--lr',         type=float, default=0.01)
    parser.add_argument('--output',     default='weights_rl.npy')
    args = parser.parse_args()

    instances = make_instances(args.dl_size, seeds=5)
    print(f"Training RL agent vs {args.opponent} | "
          f"N={len(instances)} instances × {args.n_episodes} episodes")

    # train with single agent to share weights
    # randomly sample instance per episode
    rng = np.random.default_rng(42)
    weights = None
    episode_rewards = []

    for ep in range(args.n_episodes):
        inst = instances[int(rng.integers(len(instances)))]

        # create agent (inheriting weights)
        us_data = inst.utility_space_data
        us = utility_space_from_dict(us_data, 0)
        fixed_max = _compute_fixed_max(us, inst, 0)

        agent = ReinforceExpandAgent(0, inst, fixed_max,
                                     lr=args.lr, weights=weights)

        # opponent
        opp_kwargs = {'reservation': 0.3}
        if args.opponent == 'T10':
            opp_kwargs['cost_multiplier'] = 0.5
        opp = OpponentLibrary.create(args.opponent, 1, instance=inst,
                                     **opp_kwargs)

        # simulate one episode (simplified)
        from negotiationbench.core.action import Accept, Propose, Expand, AcknowledgeExpansion

        class SimpleState:
            def __init__(self, r, mr):
                self.current_round = r
                self.max_rounds = mr

        expanded_issues = set()
        last_agent_bid = None
        last_opp_bid = None
        agreed = False
        sw = 0.0

        for r in range(1, args.max_rounds + 1):
            state = SimpleState(r, args.max_rounds)

            # agent action
            if last_opp_bid is not None:
                agent.receive_action(last_opp_bid, state)
            act_a = agent.send_action(state)

            if isinstance(act_a, Accept) and last_opp_bid is not None:
                agreed = True
                break

            if isinstance(act_a, Expand):
                iid = act_a.issue_id
                if iid not in expanded_issues:
                    # opponent response
                    from negotiationbench.core.action import Proposal
                    class FakeProposal:
                        issue_id = iid
                    resp = opp.respond_to_expansion(FakeProposal(), state) \
                        if hasattr(opp, 'respond_to_expansion') else None
                    if resp is None or getattr(resp, 'acknowledged', True):
                        expanded_issues.add(iid)
                        agent.on_space_expanded(type('I',(),{'issue_id':iid})())

            # opponent action
            if hasattr(opp, 'send_action'):
                last_opp_bid = opp.send_action(state)
            last_agent_bid = act_a

        # compute final SW (simplified)
        class FakeOutcome:
            pass
        outcome = FakeOutcome()
        outcome.sw = sw if agreed else 0.0
        agent.receive_end(outcome)

        # update
        loss = agent.update()
        weights = agent._w.copy()

        if (ep + 1) % 50 == 0:
            print(f"  Episode {ep+1}/{args.n_episodes} | loss={loss:.4f}")

    np.save(args.output, weights)
    print(f"Weights saved to {args.output}  shape={weights.shape}")


if __name__ == '__main__':
    main()
