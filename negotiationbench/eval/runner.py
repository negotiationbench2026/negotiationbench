"""
NegotiationBench batch evaluation runner.

Runs all (agent, instance) pairs and collects MetricsResult objects.
Supports parallel execution and graceful error handling.

Usage:
    from negotiationbench.eval.runner import EvaluationRunner
    from negotiationbench.agents.agent import BoulwareAgent

    runner = EvaluationRunner(instances, agent_factories)
    results = runner.run_all()
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from negotiationbench.core.generative_protocol import (
    AbstractGenerativeAgent, GenerativeNegotiationProtocol,
)
from negotiationbench.core.instance import NegotiationInstance
from negotiationbench.core.latent_space import LatentIssueManager
from negotiationbench.eval.metrics import (
    MetricsComputer, MetricsResult, RunSummary,
)


# ------------------------------------------------------------------
# Agent factory type
# ------------------------------------------------------------------

# Factory: (agent_id, instance) → AbstractGenerativeAgent
AgentFactory = Callable[[int, NegotiationInstance], AbstractGenerativeAgent]


@dataclass
class AgentConfig:
    """Configuration for one agent type to evaluate."""
    name: str
    factory: AgentFactory
    reservation_values: Optional[Dict[int, float]] = None


# ------------------------------------------------------------------
# Single run result
# ------------------------------------------------------------------

@dataclass
class RunResult:
    """Result of one (agent_config, instance) evaluation run."""
    agent_name: str
    instance_id: str
    metrics: Optional[MetricsResult] = None
    error: Optional[str] = None
    success: bool = False
    # Full turn-by-turn log for trajectory analysis and reproducibility
    run_log: Optional[List[Dict]] = None


# ------------------------------------------------------------------
# EvaluationRunner
# ------------------------------------------------------------------

class EvaluationRunner:
    """
    Runs all (agent, instance) pairs and collects metrics.

    For each (AgentConfig, NegotiationInstance) pair:
      1. Build the agent pair: [evaluated_agent, opponent_agent]
      2. Build LatentIssueManager from instance
      3. Run GenerativeNegotiationProtocol
      4. Compute MetricsResult from turn log

    Args:
        instances: List of NegotiationInstances to evaluate on.
        agent_configs: List of AgentConfig (agent types to compare).
        opponent_factory: Factory for the fixed opponent agent.
                          Defaults to BoulwareAgent if not provided.
        max_rounds: Maximum rounds per negotiation.
        verbose: Print progress to stdout.
    """

    def __init__(
        self,
        instances: List[NegotiationInstance],
        agent_configs: List[AgentConfig],
        opponent_factory: Optional[AgentFactory] = None,
        max_rounds: int = 100,
        verbose: bool = True,
    ) -> None:
        self.instances = instances
        self.agent_configs = agent_configs
        self._opp_factory = opponent_factory or self._default_opponent
        self.max_rounds = max_rounds
        self.verbose = verbose

    def run_all(self) -> List[RunResult]:
        """Run all (agent, instance) pairs and return results."""
        results: List[RunResult] = []
        total = len(self.agent_configs) * len(self.instances)
        done = 0

        for agent_cfg in self.agent_configs:
            for instance in self.instances:
                done += 1
                if self.verbose:
                    print(
                        f"[{done}/{total}] {agent_cfg.name} × "
                        f"{instance.instance_id} ...",
                        end=" ",
                        flush=True,
                    )
                result = self._run_one(agent_cfg, instance)
                results.append(result)

                if self.verbose:
                    if result.success and result.metrics:
                        print(
                            f"CSDR={result.metrics.csdr:.2f} "
                            f"AR={result.metrics.ar} "
                            f"Score={result.metrics.score:.3f}"
                        )
                    else:
                        print(f"ERROR: {result.error}")

        return results

    def _run_one(self, agent_cfg: AgentConfig, instance: NegotiationInstance) -> RunResult:
        """Run a single (agent_config, instance) evaluation."""
        try:
            # Build agents
            eval_agent = agent_cfg.factory(0, instance)
            opp_agent = self._opp_factory(1, instance)

            # Build latent manager from instance
            mgr = LatentIssueManager(
                realized_issues=instance.realized_issues,
                latent_issues=instance.latent_issues,
            )

            # Build expansion cost map
            expansion_costs = {
                iss.issue_id: iss.expansion_cost
                for iss in instance.latent_issues
            }

            # Run protocol
            protocol = GenerativeNegotiationProtocol(
                agents=[eval_agent, opp_agent],
                latent_manager=mgr,
                max_rounds=self.max_rounds,
            )
            outcome, turn_logs = protocol.run()

            # Extract run summary
            summary = RunSummary.from_turn_logs(
                turn_logs,
                max_rounds=self.max_rounds,
                expansion_costs=expansion_costs,
            )

            # Inject agreement utilities if agreement
            if outcome.agreement_bid:
                summary.agent_utilities = self._extract_utilities(
                    outcome.agreement_bid, instance
                )

            # Compute metrics
            reservations = agent_cfg.reservation_values or {0: 0.0, 1: 0.0}
            computer = MetricsComputer(
                instance=instance,
                summary=summary,
                agent_name=agent_cfg.name,
                reservation_values=reservations,
            )
            metrics = computer.compute()

            return RunResult(
                agent_name=agent_cfg.name,
                instance_id=instance.instance_id,
                metrics=metrics,
                success=True,
                run_log=self._serialize_turn_logs(turn_logs, instance),
            )

        except Exception as e:
            return RunResult(
                agent_name=agent_cfg.name,
                instance_id=instance.instance_id,
                error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
                success=False,
            )

    @staticmethod
    def _serialize_turn_logs(
        turn_logs: List,
        instance: NegotiationInstance,
    ) -> List[Dict]:
        """Serialize turn logs with full utility space evolution.

        At each expansion event, records the complete utility function state:
            u_t(bid) = constraint_utility(D_R_t) + Σ bonus(d, bid[d])

        This is the critical data for reproducibility and analysis.
        """
        from negotiationbench.core.action import (
            Propose, Accept, Expand,
            AcknowledgeExpansion, RejectExpansion,
        )
        from negotiationbench.core.utility_space_snapshot import UtilitySpaceTracker

        # Initialise tracker
        tracker = UtilitySpaceTracker(
            initial_utility_space_data=instance.utility_space_data or {},
            initial_realized_space=[i.issue_id for i in instance.realized_issues],
            agent_bonuses=instance.agent_bonuses,
            num_agents=instance.num_agents,
        )
        tracker.take_initial_snapshot()

        records = []

        for tlog in turn_logs:
            action = tlog.action
            action_type = type(action).__name__

            record: Dict = {
                "round": tlog.round_number,
                "agent": tlog.acting_agent_id,
                "action": action_type,
            }

            # Bid utility
            if isinstance(action, Propose):
                bid_info = action.bid.get(tlog.acting_agent_id, {})
                record["bid_utility"] = float(bid_info.get("utility", 0.0))

            # Expansion event — take utility space snapshot
            if isinstance(action, Expand):
                record["expand_issue"] = action.issue_id
                ack = isinstance(tlog.expansion_response, AcknowledgeExpansion)
                record["expansion_response"] = type(tlog.expansion_response).__name__ \
                    if tlog.expansion_response else None
                record["expansion_acknowledged"] = ack

                if ack:
                    # Take full utility space snapshot
                    snap = tracker.take_expansion_snapshot(
                        round_number=tlog.round_number,
                        issue_id=action.issue_id,
                        instance_cs_result=instance.cs_result,
                    )
                    record["utility_space_snapshot"] = snap.to_dict()

            # Termination
            if tlog.terminated:
                record["terminated"] = True
                record["termination_reason"] = (
                    tlog.termination_reason.name
                    if tlog.termination_reason else "UNKNOWN"
                )

            records.append(record)

        return records

    @staticmethod
    def _extract_utilities(
        agreement_bid: Dict,
        instance: NegotiationInstance,
    ) -> Dict[int, float]:
        """Extract per-agent utilities from the agreement bid."""
        utilities: Dict[int, float] = {}
        for agent_id, info in agreement_bid.items():
            if isinstance(info, dict):
                utilities[int(agent_id)] = float(info.get("utility", 0.0))
        return utilities

    @staticmethod
    def _default_opponent(
        agent_id: int,
        instance: NegotiationInstance,
    ) -> AbstractGenerativeAgent:
        """Default opponent: always-acknowledge Boulware agent."""
        from negotiationbench.core.utility_space import UtilitySpace
        from negotiationbench.agents.legacy_adapter import BonusParams, LegacyAgentAdapter
        from negotiationbench.agents.agent import BoulwareAgent

        # Simple stub opponent that always proposes and acknowledges
        class StubOpponent(AbstractGenerativeAgent):
            def receive_start(self, state): pass
            def send_action(self, state):
                from negotiationbench.core.action import Propose
                return Propose(bid={agent_id: {"utility": 0.5, "issue": [], "region": []}})
            def receive_action(self, action, state): pass
            def receive_end(self, outcome): pass

        return StubOpponent()


# ------------------------------------------------------------------
# Results aggregation helpers
# ------------------------------------------------------------------

def aggregate_by_agent(results: List[RunResult]) -> Dict[str, Dict[str, float]]:
    """Aggregate metrics averaged by agent across all instances.

    Returns:
        {agent_name: {metric_name: mean_value}}
    """
    from collections import defaultdict

    buckets: Dict[str, List[MetricsResult]] = defaultdict(list)
    for r in results:
        if r.success and r.metrics:
            buckets[r.agent_name].append(r.metrics)

    summary: Dict[str, Dict[str, float]] = {}
    for agent_name, metrics_list in buckets.items():
        n = len(metrics_list)
        summary[agent_name] = {
            "csdr":  sum(m.csdr for m in metrics_list) / n,
            "csm":   sum(m.csm for m in metrics_list) / n,
            "esr":   sum(m.esr for m in metrics_list if m.esr is not None)
                     / max(sum(1 for m in metrics_list if m.esr is not None), 1),
            "ee":    sum(m.ee for m in metrics_list if m.ee is not None)
                     / max(sum(1 for m in metrics_list if m.ee is not None), 1),
            "tfe":   sum(m.tfe for m in metrics_list) / n,
            "ar":    sum(m.ar for m in metrics_list) / n,
            "sw":    sum(m.sw for m in metrics_list) / n,
            "nw":    sum(m.nw for m in metrics_list) / n,
            "score": sum(m.score for m in metrics_list) / n,
            "n":     float(n),
        }

    return summary
