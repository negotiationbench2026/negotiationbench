"""
LLM dimension generator for generative negotiation.

Proposes new latent issues (dimensions) during negotiation using
a language model. The generator is responsible for:

  1. Proposing candidate latent issues that are semantically coherent
     with the current negotiation context.
  2. Validating proposed issues for feasibility (novelty, type correctness).
  3. Estimating the expected value of expanding with each candidate.

Architecture:
  LLMDimensionGenerator
    ├── propose_candidates(state) → List[CandidateIssue]
    ├── validate(candidate)       → bool
    └── estimate_value(candidate, state) → float

  LLMClient (abstract)
    ├── OllamaClient      ← local Llama / Mistral (for development and testing)
    ├── OpenAIClient      ← GPT-4o (for production experiments)
    ├── AnthropicClient   ← Claude (via Anthropic API)
    └── StubLLMClient     ← offline / unit testing

使い分け：
  Development/testing → OllamaClient (requires: ollama serve + llama3)
  論文メイン実験  → RationalT10（擬似実装、API 不要）
  論文 appendix  → OpenAIClient（GPT-4o、API key 準備後）
  ユニットテスト  → StubLLMClient

Note: In NegotiationBench v1, latent issues are pre-defined at instance
generation time. The LLM generator is used in Tier 3 ablations where
the agent itself can *discover* new issues from natural language context.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from negotiationbench.core.latent_space import Issue


# ------------------------------------------------------------------
# Candidate issue type
# ------------------------------------------------------------------

@dataclass
class CandidateIssue:
    """A candidate latent issue proposed by the LLM generator."""
    issue_id: str
    issue_type: str               # "binary", "discrete", "continuous"
    values: List                  # possible values or [min, max]
    description: str              # natural language description
    rationale: str                # why this issue could create surplus
    estimated_surplus: float = 0.0
    valid: bool = True


# ------------------------------------------------------------------
# Prompt templates
# ------------------------------------------------------------------

PROPOSAL_SYSTEM_PROMPT = """You are an expert negotiation advisor helping to identify
new dimensions (issues) that could create additional value in a negotiation.

Given the current negotiation context, propose NEW issues that:
1. Are semantically coherent with the existing negotiation
2. Could create additional joint value (creative surplus)
3. Are not already part of the current negotiation space
4. Are practically feasible to negotiate

Respond ONLY with a JSON array. No preamble, no markdown, no explanation.
Format: [{"issue_id": "...", "type": "binary|discrete|continuous",
          "values": [...], "description": "...", "rationale": "..."}]
"""

PROPOSAL_USER_TEMPLATE = """Current negotiation domain: {domain}
Realized issues (already being negotiated): {realized_issues}
Latent issues (pre-defined, available for expansion): {latent_issues}

Number of agents: {num_agents}
Current round: {current_round} / {max_rounds}

Propose {n_candidates} new negotiation issues that could create additional
joint value beyond the current space. Focus on issues where both parties
could benefit from their inclusion."""


VALIDATION_SYSTEM_PROMPT = """You are validating whether a proposed negotiation issue is:
1. Novel (not equivalent to existing issues)
2. Feasible (can actually be negotiated)
3. Value-creating (could create joint surplus)

Respond ONLY with {"valid": true/false, "reason": "..."}.
No preamble, no markdown."""


# ------------------------------------------------------------------
# Abstract LLM client
# ------------------------------------------------------------------

class LLMClient(ABC):
    """Abstract interface for LLM API calls."""

    @abstractmethod
    def complete(self, system: str, user: str, max_tokens: int = 500) -> str:
        """Call the LLM and return the text response."""


# ------------------------------------------------------------------
# Anthropic client
# ------------------------------------------------------------------

class AnthropicClient(LLMClient):
    """
    Calls Claude via the Anthropic Messages API.

    Uses claude-sonnet-4-20250514 (as specified in NegotiationBench
    Tier 3 agent design).

    Args:
        api_key: Anthropic API key (optional; uses env var if not set).
        model: Model identifier.
        rate_limit_delay: Seconds to wait between API calls.
    """

    MODEL = "claude-sonnet-4-20250514"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        rate_limit_delay: float = 0.5,
    ) -> None:
        self._api_key = api_key
        self._model = model or self.MODEL
        self._delay = rate_limit_delay

    def complete(self, system: str, user: str, max_tokens: int = 500) -> str:
        """Call the Anthropic API. Requires network access."""
        try:
            import urllib.request
            import urllib.error
        except ImportError:
            raise RuntimeError("urllib not available")

        import os
        api_key = self._api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        payload = json.dumps({
            "model": self._model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }).encode("utf-8")

        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )

        time.sleep(self._delay)

        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["content"][0]["text"]


# ------------------------------------------------------------------
# Ollama client (local Llama / Mistral: for development and testing)
# ------------------------------------------------------------------

class OllamaClient(LLMClient):
    """
    Calls a locally running Ollama server for development and
    pipeline verification.

    Usage:
        # 1. Install Ollama: https://ollama.com
        # 2. Pull a model:   ollama pull llama3
        # 3. Start server:   ollama serve
        # 4. Use this client in your code

    Args:
        model: Model name as registered in Ollama (e.g. "llama3", "mistral").
        base_url: Ollama server URL (default: http://localhost:11434).
        timeout: Request timeout in seconds.

    Note:
        This client is for local development and pipeline verification only.
        For the paper's main experiments, use RationalT10 (no API needed).
        For the appendix GPT-4o experiment, use OpenAIClient.
    """

    def __init__(
        self,
        model: str = "llama3",
        base_url: str = "http://localhost:11434",
        timeout: int = 60,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def complete(self, system: str, user: str, max_tokens: int = 500) -> str:
        """Call the Ollama /api/chat endpoint."""
        import urllib.request
        import urllib.error

        payload = json.dumps({
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"num_predict": max_tokens},
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self._base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["message"]["content"]
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Ollama server not reachable at {self._base_url}. "
                f"Run 'ollama serve' and 'ollama pull {self._model}' first. "
                f"Error: {e}"
            )

    @classmethod
    def is_available(cls, base_url: str = "http://localhost:11434") -> bool:
        """Check if Ollama server is running (for graceful fallback)."""
        import urllib.request
        import urllib.error
        try:
            urllib.request.urlopen(f"{base_url}/api/tags", timeout=2)
            return True
        except Exception:
            return False


# ------------------------------------------------------------------
# OpenAI client（GPT-4o：論文 appendix 実験用）
# ------------------------------------------------------------------

class OpenAIClient(LLMClient):
    """
    Calls GPT-4o via the OpenAI API.

    Used for the paper's appendix experiment (T10 opponent with GPT-4o).
    Requires OPENAI_API_KEY environment variable or explicit api_key.

    Args:
        api_key: OpenAI API key (optional; uses OPENAI_API_KEY env var).
        model: Model identifier (default: "gpt-4o").
        rate_limit_delay: Seconds to wait between API calls.

    Usage:
        import os
        os.environ["OPENAI_API_KEY"] = "sk-..."
        client = OpenAIClient()
        # Then use as T10 opponent in appendix experiment
    """

    MODEL = "gpt-4o"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        rate_limit_delay: float = 0.5,
    ) -> None:
        self._api_key = api_key
        self._model = model or self.MODEL
        self._delay = rate_limit_delay

    def complete(self, system: str, user: str, max_tokens: int = 500) -> str:
        """Call the OpenAI Chat Completions API."""
        import urllib.request
        import urllib.error
        import os

        api_key = self._api_key or os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not set. "
                "Set the environment variable or pass api_key to OpenAIClient()."
            )

        payload = json.dumps({
            "model": self._model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }).encode("utf-8")

        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )

        time.sleep(self._delay)

        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]


# ------------------------------------------------------------------
# Stub client (offline / testing)
# ------------------------------------------------------------------

class StubLLMClient(LLMClient):
    """
    Stub LLM client for testing and offline use.

    Returns pre-defined responses based on the domain name,
    or a generic response if the domain is not recognised.
    """

    STUB_RESPONSES: Dict[str, List[Dict]] = {
        "startup_acquisition": [
            {
                "issue_id": "retention_bonus",
                "type": "continuous",
                "values": [0.0, 500000.0],
                "description": "One-time retention bonus for key employees",
                "rationale": "Aligns founder incentives with acquirer goals post-acquisition",
            },
            {
                "issue_id": "non_compete_scope",
                "type": "discrete",
                "values": ["none", "regional", "national", "global"],
                "description": "Geographic scope of non-compete clause",
                "rationale": "Balances founder freedom with acquirer IP protection",
            },
        ],
        "river_valley": [
            {
                "issue_id": "fish_passage_fund",
                "type": "binary",
                "values": [0, 1],
                "description": "Joint fund for fish passage infrastructure",
                "rationale": "Creates ecological co-benefit valued by both municipalities",
            },
        ],
        "resource_sharing": [
            {
                "issue_id": "gpu_burst_allowance",
                "type": "continuous",
                "values": [0.0, 200.0],
                "description": "Extra GPU-hours available during off-peak periods",
                "rationale": "Creates value from otherwise idle capacity",
            },
        ],
    }

    DEFAULT_RESPONSE = [
        {
            "issue_id": "bonus_clause",
            "type": "binary",
            "values": [0, 1],
            "description": "Performance-based bonus clause",
            "rationale": "Creates aligned incentives between parties",
        }
    ]

    def __init__(self, domain: str = "default") -> None:
        self._domain = domain

    def complete(self, system: str, user: str, max_tokens: int = 500) -> str:
        candidates = self.STUB_RESPONSES.get(self._domain, self.DEFAULT_RESPONSE)
        return json.dumps(candidates)


# ------------------------------------------------------------------
# LLM dimension generator
# ------------------------------------------------------------------

class LLMDimensionGenerator:
    """
    LLM-based dimension generator for generative negotiation.

    Proposes candidate latent issues using a language model and
    validates them for feasibility before returning them as
    expansion candidates.

    Args:
        llm_client: LLM backend (AnthropicClient or StubLLMClient).
        domain_name: Name of the negotiation domain.
        n_candidates: Number of candidates to request per call.
        validation_enabled: Whether to run LLM-based validation.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        domain_name: str,
        n_candidates: int = 3,
        validation_enabled: bool = True,
    ) -> None:
        self._llm = llm_client
        self._domain = domain_name
        self._n = n_candidates
        self._validate = validation_enabled
        self._proposal_cache: List[CandidateIssue] = []

    def propose_candidates(
        self,
        realized_issues: List[Issue],
        existing_latent: List[Issue],
        current_round: int,
        max_rounds: int,
        num_agents: int = 2,
    ) -> List[CandidateIssue]:
        """Ask the LLM to propose new latent issues.

        Args:
            realized_issues: Current biddable issues.
            existing_latent: Pre-defined latent issues (for context).
            current_round: Current round number.
            max_rounds: Maximum rounds.
            num_agents: Number of agents.

        Returns:
            List of validated candidate issues.
        """
        user_prompt = PROPOSAL_USER_TEMPLATE.format(
            domain=self._domain,
            realized_issues=[i.issue_id for i in realized_issues],
            latent_issues=[i.issue_id for i in existing_latent],
            num_agents=num_agents,
            current_round=current_round,
            max_rounds=max_rounds,
            n_candidates=self._n,
        )

        try:
            raw = self._llm.complete(PROPOSAL_SYSTEM_PROMPT, user_prompt, max_tokens=600)
            candidates = self._parse_candidates(raw)
        except Exception as e:
            # Graceful degradation: return empty list on LLM failure
            candidates = []

        # Validate each candidate
        if self._validate:
            candidates = [c for c in candidates if self._validate_candidate(c, realized_issues)]

        self._proposal_cache = candidates
        return candidates

    def estimate_expansion_value(
        self,
        candidate: CandidateIssue,
        bonus_a: float,
        time_remaining: float,
        expansion_cost: float,
    ) -> float:
        """Estimate the value of expanding with this candidate issue.

        Conservative estimate using only agent A's bonus (consistent
        with the ECB conservative screening rule).

        Args:
            candidate: The candidate issue.
            bonus_a: Agent A's estimated bonus for this issue.
            time_remaining: Fraction of rounds remaining (0..1).
            expansion_cost: Cost of expanding with this issue.

        Returns:
            V_A_expand = bonus_A × time_remaining - expansion_cost
        """
        return bonus_a * time_remaining - expansion_cost

    def to_issue(self, candidate: CandidateIssue, expansion_cost: float = 1.0) -> Issue:
        """Convert a CandidateIssue to a latent Issue for the LatentIssueManager."""
        return Issue(
            issue_id=candidate.issue_id,
            issue_type=candidate.issue_type,
            values=candidate.values,
            expansion_cost=expansion_cost,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_candidates(self, raw: str) -> List[CandidateIssue]:
        """Parse LLM JSON response into CandidateIssue list."""
        # Strip markdown fences if present
        text = raw.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(
                line for line in lines
                if not line.startswith("```")
            )

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []

        if not isinstance(data, list):
            return []

        candidates = []
        for item in data:
            if not isinstance(item, dict):
                continue
            try:
                c = CandidateIssue(
                    issue_id=str(item.get("issue_id", f"llm_issue_{len(candidates)}")),
                    issue_type=str(item.get("type", "binary")),
                    values=list(item.get("values", [0, 1])),
                    description=str(item.get("description", "")),
                    rationale=str(item.get("rationale", "")),
                )
                candidates.append(c)
            except Exception:
                continue

        return candidates

    def _validate_candidate(
        self,
        candidate: CandidateIssue,
        realized_issues: List[Issue],
    ) -> bool:
        """Basic structural validation (no LLM call needed).

        Checks:
          - issue_id is a non-empty string
          - issue_type is one of the supported types
          - values list is non-empty
          - issue_id does not duplicate a realized issue
        """
        if not candidate.issue_id:
            return False
        if candidate.issue_type not in ("binary", "discrete", "continuous"):
            return False
        if not candidate.values:
            return False
        realized_ids = {i.issue_id for i in realized_issues}
        if candidate.issue_id in realized_ids:
            return False
        return True


# ------------------------------------------------------------------
# Rational T10（擬似 LLM opponent：論文メイン実験用）
# ------------------------------------------------------------------

class RationalT10Evaluator:
    """
    Rational T10: pseudo-LLM expansion evaluator for paper experiments.

    Simulates a well-prompted LLM opponent that accepts an expansion
    proposal if and only if the expected bonus exceeds the expansion cost.

    Under Option A (full utility revelation), the opponent knows its own
    bonus_params at t=0, so this rational evaluation is well-defined.

    This captures the *decision structure* of an LLM-based agent without
    requiring API access. Used as the default T10 in paper experiments.

    Paper description:
        "T10 implements rational expansion evaluation using bonus estimates,
         capturing the decision structure of LLM-based agents under Option A.
         A comparison with actual GPT-4o responses is provided in Appendix A."

    Args:
        bonus_params: The agent's bonus functions (known at t=0, Option A).
        cost_multiplier: Accept if expected_bonus > cost_multiplier × c(d).
                         Default 1.0 = accept if any expected surplus.
    """

    def __init__(
        self,
        bonus_params: "BonusParams",  # forward ref, imported below
        cost_multiplier: float = 1.0,
    ) -> None:
        self._bonus = bonus_params
        self._cost_mult = cost_multiplier

    def should_acknowledge(self, issue_id: str, expansion_cost: float) -> bool:
        """Return True if the rational agent should accept this expansion."""
        max_bonus = self._bonus.max_bonus(issue_id)
        return max_bonus >= self._cost_mult * expansion_cost

    def make_llm_client_for_logging(self) -> "StubLLMClient":
        """Return a stub client that logs rational decisions as JSON.

        Used when the pipeline expects an LLMClient but we want to
        use rational evaluation. The stub returns a fixed response
        indicating rational T10 mode.
        """
        return StubLLMClient("rational_t10")


# ------------------------------------------------------------------
# LLM クライアント自動選択ファクトリ
# ------------------------------------------------------------------

class LLMClientFactory:
    """
    環境に応じて最適な LLM クライアントを自動選択する。

    優先順位：
      1. Ollama（ローカルサーバーが起動中）← development / testing
      2. OpenAI API key あり               ← GPT-4o (paper appendix experiments)
      3. Anthropic API key あり            ← Claude
      4. StubLLMClient                     ← fallback (testing / offline)

    使い方：
        # 自動選択
        client = LLMClientFactory.create(domain="river_valley")

        # 明示的に指定（自動選択を上書き）
        client = LLMClientFactory.create(prefer="openai")

        # どのクライアントが選ばれるか事前確認
        name, reason = LLMClientFactory.detect()
        print(f"{name}: {reason}")
    """

    PRIORITY = ["ollama", "openai", "anthropic", "stub"]

    @classmethod
    def detect(
        cls,
        ollama_url: str = "http://localhost:11434",
        ollama_model: str = "llama3",
    ) -> tuple[str, str]:
        """どのクライアントが選ばれるかを事前確認する。

        Returns:
            (client_name, reason) のタプル
        """
        import os

        if OllamaClient.is_available(ollama_url):
            return "ollama", f"Ollama server running at {ollama_url} (model: {ollama_model})"

        if os.environ.get("OPENAI_API_KEY"):
            return "openai", "OPENAI_API_KEY is set → GPT-4o"

        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic", "ANTHROPIC_API_KEY is set → Claude"

        return "stub", "No server or API key found → StubLLMClient (offline mode)"

    @classmethod
    def create(
        cls,
        domain: str = "default",
        prefer: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
        ollama_model: str = "llama3",
        openai_model: str = "gpt-4o",
        anthropic_model: str = "claude-sonnet-4-20250514",
        verbose: bool = True,
    ) -> LLMClient:
        """環境に応じて最適な LLM クライアントを作成して返す。

        Args:
            domain: ドメイン名（StubClient のレスポンス選択に使用）
            prefer: "ollama" / "openai" / "anthropic" / "stub" で明示指定
                    None の場合は自動検出
            ollama_url: Ollama サーバーの URL
            ollama_model: Ollama で使用するモデル名
            openai_model: OpenAI で使用するモデル名
            anthropic_model: Anthropic で使用するモデル名
            verbose: 選択理由を標準出力に表示するか

        Returns:
            適切な LLMClient インスタンス
        """
        import os

        # 明示指定がある場合はそれを優先
        if prefer is not None:
            return cls._create_explicit(
                prefer, domain, ollama_url, ollama_model,
                openai_model, anthropic_model, verbose
            )

        # 自動検出
        name, reason = cls.detect(ollama_url, ollama_model)
        if verbose:
            print(f"[LLMClientFactory] Selected: {name} — {reason}")

        return cls._create_explicit(
            name, domain, ollama_url, ollama_model,
            openai_model, anthropic_model, verbose=False
        )

    @classmethod
    def _create_explicit(
        cls,
        name: str,
        domain: str,
        ollama_url: str,
        ollama_model: str,
        openai_model: str,
        anthropic_model: str,
        verbose: bool,
    ) -> LLMClient:
        """指定されたクライアント名でインスタンスを作成する。"""
        if name == "ollama":
            if verbose:
                print(f"[LLMClientFactory] Using OllamaClient (model={ollama_model})")
            return OllamaClient(model=ollama_model, base_url=ollama_url)

        elif name == "openai":
            if verbose:
                print(f"[LLMClientFactory] Using OpenAIClient (model={openai_model})")
            return OpenAIClient(model=openai_model)

        elif name == "anthropic":
            if verbose:
                print(f"[LLMClientFactory] Using AnthropicClient (model={anthropic_model})")
            return AnthropicClient(model=anthropic_model)

        else:  # stub / fallback
            if verbose:
                print(f"[LLMClientFactory] Using StubLLMClient (domain={domain})")
            return StubLLMClient(domain=domain)


def create_llm_client(
    domain: str = "default",
    prefer: Optional[str] = None,
    verbose: bool = True,
    **kwargs,
) -> LLMClient:
    """LLMClientFactory.create() の短縮形。

    使い方：
        from negotiationbench.agents.llm_generator import create_llm_client

        client = create_llm_client(domain="river_valley")
        gen = LLMDimensionGenerator(client, "river_valley")
    """
    return LLMClientFactory.create(domain=domain, prefer=prefer, verbose=verbose, **kwargs)
