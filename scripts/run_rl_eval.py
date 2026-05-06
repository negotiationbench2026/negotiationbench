"""
Evaluation script for trained RL agent.
Usage:
  python scripts/run_rl_eval.py --weights weights_t10.npy --output results_rl.json
"""
import argparse, json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from negotiationbench.core.instance_generator import InstanceGenerator
from negotiationbench.domains import DOMAINS
from negotiationbench.eval.runner import EvaluationRunner, AgentConfig
from negotiationbench.domains.opponent_library import OpponentLibrary
from negotiationbench.agents.rl_agent import TrainedRLAgent
from scripts.run_eval import _compute_fixed_max, build_agent_configs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights',   default=None)
    parser.add_argument('--dl_size',   type=int, default=9)
    parser.add_argument('--max_rounds',type=int, default=30)
    parser.add_argument('--output',    default='results_rl.json')
    args = parser.parse_args()

    weights = np.load(args.weights) if args.weights else None
    print(f"Weights: {args.weights}  shape={weights.shape if weights is not None else 'None'}")

    instances = []
    for domain_name, mod in DOMAINS.items():
        gen = InstanceGenerator(domain_name,
            mod.create_realized_issues(),
            mod.create_latent_issues()[:args.dl_size],
            2, mod.sw_star_realized_estimate())
        for cs in ['low', 'medium', 'high']:
            for seed in range(10):
                instances.append(gen.generate(cs, seed))
    print(f"N={len(instances)} instances")

    from negotiationbench.core.json_utility_space import utility_space_from_dict

    def rl_factory(agent_id, instance):
        us_data = instance.utility_space_data
        us = utility_space_from_dict(us_data, agent_id)
        fixed_max = _compute_fixed_max(us, instance, agent_id)
        if weights is not None:
            return TrainedRLAgent(agent_id, instance, fixed_max, weights)
        else:
            # untrained (random policy)
            from negotiationbench.agents.rl_agent import ReinforceExpandAgent
            return ReinforceExpandAgent(agent_id, instance, fixed_max, lr=0.0)

    rl_config = AgentConfig(
        name='RL-REINFORCE',
        factory=rl_factory,
        reservation_values={0: 0.1, 1: 0.1},
    )

    results = {}
    for opp_name in ['T6', 'T7', 'T10']:
        def make_opp(a, inst, o=opp_name):
            kw = {'reservation': 0.3}
            if o == 'T10': kw['cost_multiplier'] = 0.5
            return OpponentLibrary.create(o, a, instance=inst, **kw)

        runs = EvaluationRunner(instances, [rl_config], make_opp,
            max_rounds=args.max_rounds, verbose=False).run_all()
        ms = [r.metrics for r in runs if r.success and r.metrics]
        if ms:
            results[opp_name] = {
                'ar':   float(np.mean([m.ar   for m in ms])),
                'csdr': float(np.mean([m.csdr for m in ms])),
                'csdr_std': float(np.std([m.csdr for m in ms])),
                'sw':   float(np.mean([m.sw   for m in ms])),
                'sw_conditional': (float(np.mean([m.sw for m in ms])) /
                                   max(float(np.mean([m.ar for m in ms])),1e-6)),
                'n_exp': float(np.mean([m.n_expand_proposed for m in ms])),
            }
            print(f"vs {opp_name}: AR={results[opp_name]['ar']:.3f}  "
                  f"CSDR={results[opp_name]['csdr']:.3f}  "
                  f"SW={results[opp_name]['sw']:.3f}")

    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
