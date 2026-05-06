"""
LLM agent evaluation script
Paper Appendix B: structural verification with Gemma 4 31B

Correspondence to paper spec:
  model       : gemma4:31b (Ollama)
  N           : 60 (6 domains × 10 seeds, CS=medium fixed)
  opponents   : T6, T7, T10
  temperature : 0 (deterministic)
  seed        : 42
  action space: EXPAND: <id> / PROPOSE / ACCEPT
  bidding     : Boulware heuristic (same as ECB)
  comparison  : ECB + RL-REINFORCE (Table 4)

Prior hypotheses (paper Appendix B):
  E1: CSDR > 0      vs T6 (T6 acknowledges all expansions)
  E2: CSDR ≈ 0      vs T7 (T7 rejects all expansions)
  E3: 0 < CSDR < 0.676 vs T10 (expected lower than ECB)

Usage:
  # Step 1: Pilot (sanity check, ~10 min)
  python scripts/run_llm_eval.py \\
    --model gemma4:31b --n_instances 10 \\
    --domains river_valley --opponents T10 \\
    --output results_llm_pilot.json

  # Step 2: Full run (~2-3 hours)
  python scripts/run_llm_eval.py \\
    --model gemma4:31b --n_instances 60 \\
    --output results_llm_full.json

  # check results
  python scripts/run_llm_eval.py --summarize results_llm_full.json
"""

import argparse, hashlib, json, os, sys, time, logging
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from negotiationbench.core.instance_generator import InstanceGenerator
from negotiationbench.domains import DOMAINS
from negotiationbench.domains.opponent_library import OpponentLibrary
from negotiationbench.eval.runner import EvaluationRunner, AgentConfig
from negotiationbench.core.json_utility_space import utility_space_from_dict
from scripts.run_eval import _compute_fixed_max
import numpy as np

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# cache: (model, prompt_hash, temperature, seed) → response
# ─────────────────────────────────────────────────────────────
class PromptCache:
    def __init__(self, cache_dir=".llm_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self._hits = self._misses = 0

    def _key(self, model, prompt, temperature, seed):
        h = hashlib.sha256(
            f"{model}|{prompt}|{temperature}|{seed}".encode()
        ).hexdigest()[:16]
        return h

    def get(self, model, prompt, temperature, seed):
        p = self.cache_dir / f"{self._key(model,prompt,temperature,seed)}.json"
        if p.exists():
            self._hits += 1
            return json.loads(p.read_text())["response"]
        self._misses += 1
        return None

    def set(self, model, prompt, temperature, seed, response):
        p = self.cache_dir / f"{self._key(model,prompt,temperature,seed)}.json"
        p.write_text(json.dumps({
            "model": model, "temperature": temperature,
            "seed": seed, "response": response, "ts": time.time()
        }))

    @property
    def stats(self):
        total = self._hits + self._misses
        if total == 0: return "cache: 0 calls"
        return f"cache: {self._hits}/{total} hits ({100*self._hits//total}%)"


# ─────────────────────────────────────────────────────────────
# per-turn JSON-Lines log (for crash recovery)
# ─────────────────────────────────────────────────────────────
class TurnLogger:
    def __init__(self, path):
        self.path = Path(path)
        self._fh = open(self.path, 'a')

    def log(self, **kw):
        self._fh.write(json.dumps(kw, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self):
        self._fh.close()


# ─────────────────────────────────────────────────────────────
# Ollama call (temperature=0, fixed seed, deterministic)
# ─────────────────────────────────────────────────────────────
def call_ollama(model, prompt, temperature=0.0, seed=42):
    """Gemma 4 uses /api/chat + message.content"""
    try:
        import urllib.request, json as _json
        payload = _json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_predict": 128,
            },
        }).encode()
        req = urllib.request.Request(
            "http://localhost:11434/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = _json.loads(resp.read())
            return data["message"]["content"].strip()
    except Exception as e:
        log.warning(f"Ollama error: {e}")
        return ""


# ─────────────────────────────────────────────────────────────
# prompt template (exact match with paper Appendix B)
# ─────────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """\
Round {t}/{T}. Current DR utility: {u:.3f}.
Reservation: {r:.3f}. Last received offer: {v:.3f}.
Available latent issues:
{issues_json}
Should you EXPAND an issue, PROPOSE a bid, or ACCEPT?
Answer EXACTLY: EXPAND: <issue_id>, PROPOSE, or ACCEPT."""


def build_prompt(t, T, current_utility, reservation,
                 last_received, latent_issues):
    issues = []
    for iss in latent_issues:
        issues.append({
            "id":       iss["id"],
            "bonus_max": round(iss["bonus_max"], 3),
            "cost":      round(iss["cost"], 3),
            "net_value": round(iss["bonus_max"] - iss["cost"], 3),
        })
    return PROMPT_TEMPLATE.format(
        t=t, T=T,
        u=current_utility, r=reservation, v=last_received,
        issues_json=json.dumps(issues, ensure_ascii=False),
    )


# ─────────────────────────────────────────────────────────────
# LLM agent main body
# bidding = Boulware heuristic (same as ECB and RL-REINFORCE)
# delegate only expansion decisions to LLM
# ─────────────────────────────────────────────────────────────
class LLMExpandAgent:
    def __init__(self, agent_id, instance, fixed_max_utility,
                 model, cache, turn_logger, temperature=0.0, seed=42):
        self._id       = agent_id
        self._instance = instance
        self._model    = model
        self._cache    = cache
        self._logger   = turn_logger
        self._temp     = temperature
        self._seed     = seed

        us = utility_space_from_dict(instance.utility_space_data, agent_id)
        us._fixed_max_utility = fixed_max_utility
        self._us          = us
        self._reservation = 0.40 * (us._profile.max_utility / fixed_max_utility)
        self._expanded    = set()
        self._last_recv   = 0.0

    def get_name(self):
        return f"LLM-{self._model}"

    def receive_start(self, state): pass

    def receive_action(self, action, state):
        if not hasattr(action, 'bid'):
            return
        for aid, info in action.bid.items():
            if aid != self._id and isinstance(info, dict):
                if 'utility' in info and info['utility'] is not None:
                    self._last_recv = float(info['utility'])
                    return

    def send_action(self, state):
        from negotiationbench.core.action import Accept, Propose, Expand

        t, T = state.current_round, state.max_rounds
        beta  = max(2.0, 8.0 * T / 100)
        thresh = 1.0 - (1.0 - self._reservation) * (t / T) ** beta

        # accept check
        if self._last_recv >= thresh:
            return Accept()

        # remaining latent issues
        remaining = [i for i in self._instance.latent_issues
                     if i.issue_id not in self._expanded]

        if remaining and t < T * 0.8:
            # organize bonus info (Option A: own info only)
            bonuses = self._instance.agent_bonuses.get(self._id, {})
            latent_info = []
            for iss in remaining[:6]:   # max 6 issues
                bf = bonuses.get(iss.issue_id)
                try:
                    bmax = max(bf.evaluate(p) for p in bf.params
                               if isinstance(p, (int, float))) if bf else 0.0
                except Exception:
                    bmax = 0.0
                latent_info.append({
                    "id":       iss.issue_id,
                    "bonus_max": bmax,
                    "cost":      iss.expansion_cost,
                })

            prompt = build_prompt(
                t=t, T=T,
                current_utility=thresh,
                reservation=self._reservation,
                last_received=self._last_recv,
                latent_issues=latent_info,
            )

            # check cache
            response = self._cache.get(self._model, prompt, self._temp,
                                        self._seed + t)
            if response is None:
                response = call_ollama(self._model, prompt,
                                        self._temp, self._seed + t)
                self._cache.set(self._model, prompt, self._temp,
                                 self._seed + t, response)

            # turn log
            self._logger.log(
                round=t,
                agent_id=self._id,
                model=self._model,
                prompt=prompt,
                response=response,
                instance_id=getattr(self._instance, 'instance_id', '?'),
                timestamp=time.time(),
            )

            # parse response
            resp = response.strip()
            if resp.upper().startswith("EXPAND:"):
                issue_id = resp[7:].strip()
                if any(i.issue_id == issue_id for i in remaining):
                    self._expanded.add(issue_id)
                    return Expand(issue_id=issue_id)
                # issue_id mismatch → fallthrough to Propose

        # Bid (Boulware heuristic)
        bid = self._us.get_bid_at_utility(thresh)
        if bid:
            return Propose(bid={self._id: {
                'utility': bid.utility,
                'issue':   bid.issues,
                'region':  bid.regions,
            }})
        return Propose(bid={self._id: {
            'utility': self._reservation,
            'issue': [], 'region': [],
        }})

    def send_expansion_response(self, proposal):
        from negotiationbench.core.action import AcknowledgeExpansion
        return AcknowledgeExpansion(proposal.issue_id)

    def on_space_expanded(self, issue): pass
    def receive_end(self, outcome):     pass


# ─────────────────────────────────────────────────────────────
# display result summary
# ─────────────────────────────────────────────────────────────
def summarize(path):
    data = json.loads(Path(path).read_text())
    print(f"\n{'='*55}")
    print(f"{'Agent':<18} {'Opp':>5}  {'AR':>6}  {'CSDR':>6}  "
          f"{'SW':>6}  {'n_exp':>6}")
    print(f"{'-'*55}")

    # comparison values from paper Table 4
    ecb_ref  = {'T6': (.994,.676,.858,15.2),
                'T7': (.983,.000,.786,15.2),
                'T10':(.706,.260,.612,12.1)}
    rl_ref   = {'T6': (1.000,.000,1.000,0.0),
                'T7': (1.000,.000,1.000,0.0),
                'T10':(1.000,.000,1.000,0.0)}

    for opp, vals in data.items():
        print(f"  {'LLM-Gemma4-31':<16} {opp:>5}  "
              f"{vals['ar']:>6.3f}  {vals['csdr']:>6.3f}  "
              f"{vals['sw']:>6.3f}  {vals['n_exp']:>6.1f}")

    print(f"\n  {'ECB (ref)':<16}", end="")
    for opp in ['T6','T7','T10']:
        ar,csdr,sw,ne = ecb_ref[opp]
        print(f"\n  {'ECB (ref)':<16} {opp:>5}  "
              f"{ar:>6.3f}  {csdr:>6.3f}  {sw:>6.3f}  {ne:>6.1f}",
              end="")
    print()

    # hypothesis verification
    print(f"\nPrior hypothesis verification:")
    llm = data
    e1 = llm.get('T6',{}).get('csdr',0) > 0
    e2 = llm.get('T7',{}).get('csdr',0) < 0.05
    e3 = (0 < llm.get('T10',{}).get('csdr',0) < 0.676)
    for label, ok in [("E1 (CSDR>0 vs T6)", e1),
                       ("E2 (CSDR≈0 vs T7)", e2),
                       ("E3 (0<CSDR<0.676 vs T10)", e3)]:
        print(f"  {'✅' if ok else '❌'} {label}")


# ─────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',       default='gemma4:31b')
    parser.add_argument('--n_instances', type=int, default=60)
    parser.add_argument('--dl_size',     type=int, default=9)
    parser.add_argument('--max_rounds',  type=int, default=30)
    parser.add_argument('--domains',     default=None,
                        help='comma-separated (default: all 6)')
    parser.add_argument('--opponents',   default='T6,T7,T10')
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--seed',        type=int,   default=42)
    parser.add_argument('--output',      default='results_llm.json')
    parser.add_argument('--cache_dir',   default='.llm_cache')
    parser.add_argument('--log_file',    default='llm_turns.jsonl')
    parser.add_argument('--summarize',   default=None,
                        help='display JSON file summary and exit')
    args = parser.parse_args()

    if args.summarize:
        summarize(args.summarize)
        return

    cache       = PromptCache(args.cache_dir)
    turn_logger = TurnLogger(args.log_file)

    # generate instances
    # paper spec: 6 domains × 10 seeds, CS=medium fixed
    domain_filter = args.domains.split(',') if args.domains else None
    seeds = max(1, args.n_instances // (len(domain_filter or DOMAINS) * 1))
    seeds = min(seeds, 10)  # max 10 seeds

    instances = []
    for dn, mod in DOMAINS.items():
        if domain_filter and dn not in domain_filter:
            continue
        gen = InstanceGenerator(
            dn,
            mod.create_realized_issues(),
            mod.create_latent_issues()[:args.dl_size],
            2,
            mod.sw_star_realized_estimate(),
        )
        for s in range(seeds):
            instances.append(gen.generate('medium', s))

    log.info(f"N={len(instances)} instances | model={args.model} | "
             f"opponents={args.opponents}")

    # check Ollama is running (urllib = stdlib)
    try:
        import urllib.request
        urllib.request.urlopen("http://localhost:11434", timeout=3)
    except Exception:
        log.error("Ollama is not running. Please run `ollama serve` first.")
        sys.exit(1)

    results = {}
    for opp_name in args.opponents.split(','):
        def make_opp(a, inst, o=opp_name):
            kw = {'reservation': 0.3}
            if o == 'T10':
                kw['cost_multiplier'] = 0.5
            return OpponentLibrary.create(o, a, instance=inst, **kw)

        def llm_factory(aid, inst,
                         _m=args.model, _c=cache, _l=turn_logger):
            us = utility_space_from_dict(inst.utility_space_data, aid)
            fm = _compute_fixed_max(us, inst, aid)
            return LLMExpandAgent(aid, inst, fm, _m, _c, _l,
                                   args.temperature, args.seed)

        cfg = AgentConfig(
            name=f'LLM-Gemma4-31',
            factory=llm_factory,
            reservation_values={0: 0.1, 1: 0.1},
        )
        runs = EvaluationRunner(instances, [cfg], make_opp,
                                 max_rounds=args.max_rounds,
                                 verbose=True).run_all()
        ms = [r.metrics for r in runs if r.success and r.metrics]
        if ms:
            results[opp_name] = {
                'ar':       float(np.mean([m.ar    for m in ms])),
                'csdr':     float(np.mean([m.csdr  for m in ms])),
                'csdr_std': float(np.std ([m.csdr  for m in ms])),
                'sw':       float(np.mean([m.sw    for m in ms])),
                'n_exp':    float(np.mean([m.n_expand_proposed for m in ms])),
                'n':        len(ms),
            }
            log.info(f"vs {opp_name}: AR={results[opp_name]['ar']:.3f}  "
                     f"CSDR={results[opp_name]['csdr']:.3f}  "
                     f"n_exp={results[opp_name]['n_exp']:.1f}")

    Path(args.output).write_text(json.dumps(results, indent=2))
    log.info(f"Saved → {args.output}")
    log.info(cache.stats)
    turn_logger.close()

    # display hypothesis verification immediately
    print()
    summarize(args.output)


if __name__ == '__main__':
    main()
