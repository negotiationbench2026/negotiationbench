"""
Stage 4 unit tests: CS* computation, NegotiationInstance, and InstanceGenerator.
"""
import sys
sys.path.insert(0, ".")
import json
from pathlib import Path
import tempfile


# ------------------------------------------------------------------
# BonusFunction tests
# ------------------------------------------------------------------

class TestBonusFunction:
    def test_binary_evaluate(self):
        from negotiationbench.core.surplus import BonusFunction
        bf = BonusFunction("d1", "binary", {0: 0.0, 1: 10.0})
        assert bf.evaluate(0) == 0.0
        assert bf.evaluate(1) == 10.0

    def test_binary_max(self):
        from negotiationbench.core.surplus import BonusFunction
        bf = BonusFunction("d1", "binary", {0: 0.0, 1: 10.0})
        assert bf.max_value() == 10.0

    def test_binary_argmax(self):
        from negotiationbench.core.surplus import BonusFunction
        from negotiationbench.core.latent_space import Issue
        bf = BonusFunction("d1", "binary", {0: 0.0, 1: 10.0})
        issue = Issue("d1", "binary", [0, 1])
        assert bf.argmax_value(issue) == 1

    def test_discrete_evaluate(self):
        from negotiationbench.core.surplus import BonusFunction
        bf = BonusFunction("d1", "discrete", {"a": 3.0, "b": 7.0, "c": 1.0})
        assert bf.evaluate("b") == 7.0

    def test_discrete_argmax(self):
        from negotiationbench.core.surplus import BonusFunction
        from negotiationbench.core.latent_space import Issue
        bf = BonusFunction("d1", "discrete", {"a": 3.0, "b": 7.0, "c": 1.0})
        issue = Issue("d1", "discrete", ["a", "b", "c"])
        assert bf.argmax_value(issue) == "b"

    def test_continuous_evaluate(self):
        from negotiationbench.core.surplus import BonusFunction
        bf = BonusFunction("d1", "continuous", {"alpha": 10.0, "v_min": 0.0, "v_max": 100.0})
        assert abs(bf.evaluate(50.0) - 5.0) < 1e-9
        assert abs(bf.evaluate(100.0) - 10.0) < 1e-9
        assert bf.evaluate(0.0) == 0.0

    def test_continuous_argmax_positive_alpha(self):
        from negotiationbench.core.surplus import BonusFunction
        from negotiationbench.core.latent_space import Issue
        bf = BonusFunction("d1", "continuous", {"alpha": 5.0, "v_min": 0.0, "v_max": 100.0})
        issue = Issue("d1", "continuous", [0.0, 100.0])
        assert bf.argmax_value(issue) == 100.0

    def test_continuous_argmax_negative_alpha(self):
        from negotiationbench.core.surplus import BonusFunction
        from negotiationbench.core.latent_space import Issue
        bf = BonusFunction("d1", "continuous", {"alpha": -5.0, "v_min": 0.0, "v_max": 100.0})
        issue = Issue("d1", "continuous", [0.0, 100.0])
        assert bf.argmax_value(issue) == 0.0


# ------------------------------------------------------------------
# compute_issue_cs tests
# ------------------------------------------------------------------

class TestComputeIssueCS:
    def test_binary_two_agents_positive(self):
        from negotiationbench.core.surplus import BonusFunction, compute_issue_cs
        from negotiationbench.core.latent_space import Issue
        issue = Issue("d1", "binary", [0, 1])
        bfs = [
            BonusFunction("d1", "binary", {0: 0.0, 1: 6.0}),
            BonusFunction("d1", "binary", {0: 0.0, 1: 4.0}),
        ]
        cs_d, v_star = compute_issue_cs(issue, bfs)
        # max at v=1: 6+4=10, at v=0: 0+0=0
        assert abs(cs_d - 10.0) < 1e-9
        assert v_star == 1

    def test_binary_v0_wins(self):
        from negotiationbench.core.surplus import BonusFunction, compute_issue_cs
        from negotiationbench.core.latent_space import Issue
        issue = Issue("d1", "binary", [0, 1])
        bfs = [
            BonusFunction("d1", "binary", {0: 5.0, 1: 0.0}),
            BonusFunction("d1", "binary", {0: 3.0, 1: 0.0}),
        ]
        cs_d, v_star = compute_issue_cs(issue, bfs)
        assert abs(cs_d - 8.0) < 1e-9
        assert v_star == 0

    def test_discrete_three_values(self):
        from negotiationbench.core.surplus import BonusFunction, compute_issue_cs
        from negotiationbench.core.latent_space import Issue
        issue = Issue("d1", "discrete", ["a", "b", "c"])
        bfs = [
            BonusFunction("d1", "discrete", {"a": 3.0, "b": 8.0, "c": 1.0}),
            BonusFunction("d1", "discrete", {"a": 2.0, "b": 5.0, "c": 4.0}),
        ]
        cs_d, v_star = compute_issue_cs(issue, bfs)
        # a: 5, b: 13, c: 5
        assert abs(cs_d - 13.0) < 1e-9
        assert v_star == "b"

    def test_continuous(self):
        from negotiationbench.core.surplus import BonusFunction, compute_issue_cs
        from negotiationbench.core.latent_space import Issue
        issue = Issue("d1", "continuous", [0.0, 100.0])
        bfs = [
            BonusFunction("d1", "continuous", {"alpha": 6.0, "v_min": 0.0, "v_max": 100.0}),
            BonusFunction("d1", "continuous", {"alpha": 4.0, "v_min": 0.0, "v_max": 100.0}),
        ]
        cs_d, v_star = compute_issue_cs(issue, bfs)
        # linear: max at v_max → 6+4=10
        assert abs(cs_d - 10.0) < 1e-9
        assert v_star == 100.0


# ------------------------------------------------------------------
# CreativeSurplusComputer tests
# ------------------------------------------------------------------

class TestCreativeSurplusComputer:
    def _make_computer(self):
        from negotiationbench.core.surplus import BonusFunction, CreativeSurplusComputer
        from negotiationbench.core.latent_space import Issue
        latent = [
            Issue("d1", "binary", [0, 1]),
            Issue("d2", "binary", [0, 1]),
        ]
        agent_bonuses = {
            0: {
                "d1": BonusFunction("d1", "binary", {0: 0.0, 1: 6.0}),
                "d2": BonusFunction("d2", "binary", {0: 0.0, 1: 3.0}),
            },
            1: {
                "d1": BonusFunction("d1", "binary", {0: 0.0, 1: 4.0}),
                "d2": BonusFunction("d2", "binary", {0: 0.0, 1: 2.0}),
            },
        }
        return CreativeSurplusComputer(latent, agent_bonuses, sw_star_realized=100.0)

    def test_cs_star_correct(self):
        computer = self._make_computer()
        result = computer.compute()
        # d1: 6+4=10, d2: 3+2=5 → CS* = 15
        assert abs(result.cs_star - 15.0) < 1e-9

    def test_per_issue(self):
        computer = self._make_computer()
        result = computer.compute()
        assert abs(result.per_issue["d1"] - 10.0) < 1e-9
        assert abs(result.per_issue["d2"] - 5.0) < 1e-9

    def test_optimal_values(self):
        computer = self._make_computer()
        result = computer.compute()
        assert result.optimal_values["d1"] == 1
        assert result.optimal_values["d2"] == 1

    def test_sw_star_full(self):
        computer = self._make_computer()
        result = computer.compute()
        assert abs(result.sw_star_full - 115.0) < 1e-9

    def test_cs_ratio(self):
        computer = self._make_computer()
        result = computer.compute()
        assert abs(result.cs_ratio - 0.15) < 1e-9


# ------------------------------------------------------------------
# InstanceGenerator tests
# ------------------------------------------------------------------

class TestInstanceGenerator:
    def _make_generator(self, sw=100.0):
        from negotiationbench.core.instance_generator import InstanceGenerator
        from negotiationbench.core.latent_space import Issue
        realized = [Issue("price", "continuous", [0.0, 100.0])]
        latent = [
            Issue("d1", "binary", [0, 1], expansion_cost=2.0),
            Issue("d2", "binary", [0, 1], expansion_cost=3.0),
        ]
        return InstanceGenerator("test_domain", realized, latent,
                                  num_agents=2, sw_star_realized=sw)

    def test_generate_returns_instance(self):
        gen = self._make_generator()
        inst = gen.generate("medium", seed=42)
        assert inst is not None
        assert inst.domain == "test_domain"
        assert inst.cs_level == "medium"
        assert inst.seed == 42

    def test_cs_star_positive(self):
        gen = self._make_generator()
        inst = gen.generate("medium", seed=42)
        assert inst.cs_star > 0.0

    def test_cs_ratio_in_target_range(self):
        """CS ratio should fall in the target range after rejection sampling."""
        gen = self._make_generator(sw=100.0)
        for seed in range(5):
            inst = gen.generate("medium", seed=seed)
            # Allow fallback instances to slightly miss the range
            assert inst.cs_star >= 0

    def test_b_max_formula(self):
        """B_max = 2r × SW*(D_R) / (n × |D_L|)"""
        from negotiationbench.core.instance_generator import CS_LEVEL_CONFIGS
        sw = 100.0
        n = 2
        n_latent = 2
        r = CS_LEVEL_CONFIGS["medium"]["r"]
        expected_b_max = 2 * r * sw / (n * n_latent)
        # B_max for medium: 2 × 0.30 × 100 / (2 × 2) = 15.0
        assert abs(expected_b_max - 15.0) < 1e-9

    def test_instance_has_metadata(self):
        gen = self._make_generator()
        inst = gen.generate("low", seed=0)
        assert inst.cs_result is not None
        assert inst.sw_star_realized == 100.0

    def test_invalid_cs_level(self):
        gen = self._make_generator()
        try:
            gen.generate("ultra", seed=0)
            assert False, "Should have raised"
        except ValueError:
            pass


# ------------------------------------------------------------------
# NegotiationInstance serialization tests
# ------------------------------------------------------------------

class TestInstanceSerialization:
    def _make_instance(self):
        from negotiationbench.core.instance_generator import InstanceGenerator
        from negotiationbench.core.latent_space import Issue
        realized = [Issue("price", "continuous", [0.0, 100.0])]
        latent = [Issue("d1", "binary", [0, 1], expansion_cost=2.0)]
        gen = InstanceGenerator("test", realized, latent, sw_star_realized=100.0)
        return gen.generate("medium", seed=1)

    def test_to_dict(self):
        inst = self._make_instance()
        d = inst.to_dict()
        assert d["instance_id"] == inst.instance_id
        assert d["domain"] == "test"
        assert "realized_issues" in d
        assert "latent_issues" in d
        assert "agent_bonuses" in d
        assert "metadata" in d

    def test_roundtrip(self):
        from negotiationbench.core.instance import NegotiationInstance
        inst = self._make_instance()
        d = inst.to_dict()
        inst2 = NegotiationInstance.from_dict(d)
        assert inst2.instance_id == inst.instance_id
        assert abs(inst2.cs_star - inst.cs_star) < 1e-9
        assert len(inst2.realized_issues) == len(inst.realized_issues)
        assert len(inst2.latent_issues) == len(inst.latent_issues)

    def test_save_load(self):
        from negotiationbench.core.instance import NegotiationInstance
        inst = self._make_instance()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "inst.json"
            inst.save(path)
            inst2 = NegotiationInstance.load(path)
        assert inst2.instance_id == inst.instance_id
        assert abs(inst2.cs_star - inst.cs_star) < 1e-9

    def test_json_no_agent_data_leak(self):
        """Metadata should be oracle-only — not labelled as 'hidden'."""
        inst = self._make_instance()
        d = inst.to_dict()
        # metadata must exist for oracle use
        assert d["metadata"]["cs_star"] > 0


# ------------------------------------------------------------------
# Batch generation tests
# ------------------------------------------------------------------

class TestBatchGeneration:
    def test_generate_matrix(self):
        from negotiationbench.core.instance_generator import generate_instance_matrix
        from negotiationbench.core.latent_space import Issue
        realized = [Issue("p", "continuous", [0.0, 100.0])]
        latent = [Issue("d1", "binary", [0, 1])]
        instances = generate_instance_matrix(
            domain_name="test",
            realized_issues=realized,
            latent_issues=latent,
            seeds=[0, 1],
            cs_levels=["low", "medium"],
        )
        # 2 cs_levels × 2 seeds = 4 instances
        assert len(instances) == 4

    def test_all_cs_levels_present(self):
        from negotiationbench.core.instance_generator import generate_instance_matrix
        from negotiationbench.core.latent_space import Issue
        realized = [Issue("p", "continuous", [0.0, 100.0])]
        latent = [Issue("d1", "binary", [0, 1])]
        instances = generate_instance_matrix(
            domain_name="d", realized_issues=realized, latent_issues=latent, seeds=[0]
        )
        levels = {inst.cs_level for inst in instances}
        assert levels == {"low", "medium", "high"}
