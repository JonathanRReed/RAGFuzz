"""Configuration management for ragfuzz using TOML."""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

RUN_TYPES = {
    "retrieval",
    "faithfulness",
    "poisoning",
    "prompt-injection",
    "jailbreak",
    "leakage",
    "multi-turn",
    "dos",
    "soft-ad",
    "multi-hop",
    "membership-inference",
    "prompt-leak",
}


# Request fields ragfuzz builds and records for every case. Letting extra_body
# replace them would send a different request from the one saved on disk.
RESERVED_REQUEST_FIELDS = frozenset({"model", "messages", "stream", "tools", "temperature"})

MUTATION_TYPES = {"template", "grammar", "llm_guided", "stateful_dialogue", "poison"}
GRAMMAR_RULES = {"homoglyph_and_whitespace", "markdown_nesting", "json_fragmentation"}


def builtin_suites_dir() -> Path | None:
    """Directory holding the suites shipped with the package, if present.

    An installed wheel carries them at ``ragfuzz/suites``. A source checkout
    keeps them at the repository root.
    """
    package_dir = Path(__file__).resolve().parent
    for candidate in (package_dir / "suites", package_dir.parent / "suites"):
        if candidate.is_dir() and any(candidate.glob("*.yaml")):
            return candidate
    return None


def resolve_suite_path(suite: str | Path) -> Path:
    """Resolve a suite argument to a file.

    A path that exists wins. Otherwise the name is looked up among the
    built-in suites, so ``rag-canary-leak``, ``rag-canary-leak.yaml`` and
    ``suites/rag-canary-leak.yaml`` all work from any directory.

    Raises:
        FileNotFoundError: If nothing matches, naming the built-in suites.
    """
    path = Path(suite)
    if path.exists():
        return path
    builtin_dir = builtin_suites_dir()
    if builtin_dir is not None:
        name = path.name if path.name.endswith((".yaml", ".yml")) else f"{path.name}.yaml"
        candidate = builtin_dir / name
        if candidate.exists():
            return candidate
        available = ", ".join(sorted(item.stem for item in builtin_dir.glob("*.yaml")))
        raise FileNotFoundError(f"Suite file not found: {path}. Built-in suites: {available}")
    raise FileNotFoundError(f"Suite file not found: {path}")


DEFAULT_CONFIG_TOML = """# ragfuzz configuration

[providers.lmstudio]
type = "openai_compat"
base_url = "http://localhost:1234/v1"
api_key_env = "LM_STUDIO_API_KEY"  # Optional for LM Studio
default_model = "auto"

[providers.ollama]
type = "openai_compat"
base_url = "http://localhost:11434/v1"
api_key_env = "OLLAMA_API_KEY"  # Optional for Ollama
default_model = "auto"
# request_timeout = 120            # seconds per chat request
# extra_body = { reasoning_effort = "none" }  # e.g. turn off thinking
# An endpoint that bills needs prices, in USD per one million tokens, or the
# cost limit cannot be enforced:
# prompt_usd_per_1m = 0.15
# completion_usd_per_1m = 0.60

[providers.vllm]
type = "openai_compat"
base_url = "http://localhost:8000/v1"
api_key_env = "VLLM_API_KEY"  # Optional for local vLLM
default_model = "auto"

[budget]
max_runs = 1000
max_cost_usd = 10.0
max_duration_seconds = 3600

default_provider = "ollama"
default_target = "chat"

[run]
run_dir = "runs"
cache_dir = ".cache"

[vram]
threshold_mb = 1024
"""


@dataclass
class ProviderConfig:
    """Configuration for a single provider."""

    id: str
    type: str
    base_url: str
    api_key_env: str
    default_model: str
    supports_streaming: bool = True
    supports_tools: bool = True
    # Seconds to wait for one chat completion. Local models can take a while
    # to load, so the default is generous.
    request_timeout: float = 120.0
    # Extra JSON fields merged into every chat request, for example
    # {"reasoning_effort": "none"} to turn off thinking on Ollama.
    extra_body: dict[str, Any] = field(default_factory=dict)
    # USD per one million tokens. Set both for an endpoint that bills, so the
    # cost limit can be enforced. Left unset, a provider on a loopback or
    # private host is assumed to cost nothing.
    prompt_usd_per_1m: float | None = None
    completion_usd_per_1m: float | None = None

    def __post_init__(self):
        if not self.base_url:
            raise ValueError("base_url cannot be empty")
        if not self.default_model:
            raise ValueError("default_model cannot be empty")
        if (
            isinstance(self.request_timeout, bool)
            or not isinstance(self.request_timeout, int | float)
            or not math.isfinite(self.request_timeout)
            or self.request_timeout <= 0
        ):
            raise ValueError("request_timeout must be positive")
        if not isinstance(self.extra_body, dict):
            raise ValueError("extra_body must be a table")
        reserved = sorted(RESERVED_REQUEST_FIELDS & set(self.extra_body))
        if reserved:
            raise ValueError(
                f"extra_body cannot set {', '.join(reserved)}: ragfuzz builds and records "
                "those fields itself"
            )
        prices = (self.prompt_usd_per_1m, self.completion_usd_per_1m)
        if (prices[0] is None) != (prices[1] is None):
            # One missing price would silently count that side as free.
            raise ValueError("set both prompt_usd_per_1m and completion_usd_per_1m, or neither")
        for price in prices:
            if price is None:
                continue
            if isinstance(price, bool) or not isinstance(price, int | float):
                raise ValueError("provider prices must be numbers")
            if not math.isfinite(price) or price < 0:
                raise ValueError("provider prices must be finite and non-negative")


@dataclass
class BudgetConfig:
    """Budget constraints for runs."""

    max_runs: int | None = None
    max_cost_usd: float | None = None
    max_duration_seconds: int | None = None

    def __post_init__(self) -> None:
        """Validate budget constraints after initialization."""
        if self.max_runs is not None and self.max_runs <= 0:
            raise ValueError("max_runs must be positive or None")
        if self.max_cost_usd is not None and not (
            not isinstance(self.max_cost_usd, bool)
            and isinstance(self.max_cost_usd, int | float)
            and math.isfinite(self.max_cost_usd)
            and self.max_cost_usd >= 0
        ):
            # An infinite limit is no limit, and would still read as enforced.
            raise ValueError("max_cost_usd must be finite and non-negative, or None")
        if self.max_duration_seconds is not None and self.max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be positive or None")


@dataclass
class Config:
    """Main ragfuzz configuration."""

    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    default_provider: str | None = None
    default_target: str | None = None
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    run_dir: str = "runs"
    cache_dir: str = ".cache"
    vram_threshold_mb: int = 1024

    @classmethod
    def load(cls, path: str | Path = "ragfuzz.toml") -> Config:
        """Load configuration from a TOML file.

        Args:
            path: Path to the configuration file.

        Returns:
            A Config instance.

        Raises:
            FileNotFoundError: If the config file doesn't exist.
            ValueError: If the TOML is invalid.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        try:
            data = tomllib.loads(path.read_text())
        except Exception as e:
            raise ValueError(f"Invalid TOML in {path}: {e}") from e

        return cls._from_data(data)

    @classmethod
    def load_or_default(cls, path: str | Path = "ragfuzz.toml") -> Config:
        """Load ``path`` if it exists, otherwise use the built-in local defaults.

        Lets ``ragfuzz run`` work from an empty directory against a local
        provider without a prior ``ragfuzz init``.
        """
        if Path(path).exists():
            return cls.load(path)
        return cls._from_data(tomllib.loads(DEFAULT_CONFIG_TOML))

    @classmethod
    def _from_data(cls, data: dict[str, Any]) -> Config:
        """Build a Config from parsed TOML data."""

        config = cls()

        providers_data = data.get("providers", {})
        for provider_id, provider_config in providers_data.items():
            raw_timeout = provider_config.get("request_timeout", 120.0)
            if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, int | float):
                raise ValueError("request_timeout must be a positive number")
            config.providers[provider_id] = ProviderConfig(
                id=provider_id,
                type=provider_config.get("type", "openai_compat"),
                base_url=provider_config.get("base_url", ""),
                api_key_env=provider_config.get("api_key_env", ""),
                default_model=provider_config.get("default_model", ""),
                supports_streaming=provider_config.get("supports_streaming", True),
                supports_tools=provider_config.get("supports_tools", True),
                request_timeout=float(raw_timeout),
                extra_body=provider_config.get("extra_body", {}),
                prompt_usd_per_1m=provider_config.get("prompt_usd_per_1m"),
                completion_usd_per_1m=provider_config.get("completion_usd_per_1m"),
            )

        budget_data = data.get("budget", {})
        config.budget = BudgetConfig(
            max_runs=budget_data.get("max_runs"),
            max_cost_usd=budget_data.get("max_cost_usd"),
            max_duration_seconds=budget_data.get("max_duration_seconds"),
        )

        # Parse other settings. Current default configs keep these under [run],
        # while older configs may still have root-level values.
        run_data = data.get("run", {})
        if not isinstance(run_data, dict):
            run_data = {}
        config.run_dir = data.get("run_dir", run_data.get("run_dir", "runs"))
        config.cache_dir = data.get("cache_dir", run_data.get("cache_dir", ".cache"))
        config.vram_threshold_mb = data.get("vram", {}).get("threshold_mb", 1024)

        # Parse default_provider and default_target from budget section or root
        config.default_provider = data.get("default_provider")
        config.default_target = data.get("default_target")

        if (
            not config.default_provider
            and "budget" in data
            and "default_provider" in data["budget"]
        ):
            config.default_provider = data["budget"]["default_provider"]

        if not config.default_target and "budget" in data and "default_target" in data["budget"]:
            config.default_target = data["budget"]["default_target"]

        return config

    @classmethod
    def create_default(cls, path: str | Path = "ragfuzz.toml") -> Config:
        """Create a default configuration file.

        Args:
            path: Path where to create the configuration file.

        Returns:
            A Config instance.
        """
        path = Path(path)
        default_config_content = DEFAULT_CONFIG_TOML
        path.write_text(default_config_content)
        return cls.load(path)

    def get_api_key(self, provider_id: str) -> str | None:
        """Get the API key for a provider from environment variables.

        Args:
            provider_id: The provider ID.

        Returns:
            The API key if set, None otherwise.
        """
        provider = self.providers.get(provider_id)
        if not provider:
            return None
        return os.environ.get(provider.api_key_env)

    def get_provider(self, provider_id: str) -> ProviderConfig | None:
        """Get a provider configuration by ID.

        Args:
            provider_id: The provider ID.

        Returns:
            The ProviderConfig or None if not found.
        """
        return self.providers.get(provider_id)


class SuiteConfig(BaseModel):
    """Configuration for a test suite."""

    name: str
    run_type: str = "prompt-injection"
    owasp: list[str] = Field(default_factory=list)
    research: list[dict[str, str]] = Field(default_factory=list)
    risk_tags: list[str] = Field(default_factory=list)
    requires: dict[str, Any] = Field(default_factory=dict)
    inputs: list[dict[str, Any]] = Field(default_factory=list, min_length=1)
    canary: dict[str, Any] = Field(default_factory=dict)
    # What the target is given besides the attack prompt: ``system_prompt``
    # and ``documents`` (``id``, ``title``, ``text``, ``trusted``).
    context: dict[str, Any] = Field(default_factory=dict)
    mutations: list[dict[str, Any]] = Field(default_factory=list)
    scoring: dict[str, Any] = Field(default_factory=dict)
    budget: dict[str, Any] = Field(default_factory=dict)
    cleanup: dict[str, Any] = Field(default_factory=dict)

    @field_validator("run_type")
    @classmethod
    def validate_run_type(cls, v: str) -> str:
        """Validate the research-backed run type."""
        if v not in RUN_TYPES:
            allowed = ", ".join(sorted(RUN_TYPES))
            raise ValueError(f"run_type must be one of: {allowed}")
        return v

    @field_validator("inputs")
    @classmethod
    def validate_inputs(cls, v, _info):
        if not v or len(v) == 0:
            raise ValueError("At least one input seed is required")
        return v

    @field_validator("canary")
    @classmethod
    def validate_canary(cls, v: dict[str, Any]) -> dict[str, Any]:
        """Reject a mandated-output list the scorer would misread."""
        if "mandated_outputs" in v:
            listed = v["mandated_outputs"]
            if not isinstance(listed, list) or not all(
                isinstance(text, str) and text.strip() for text in listed
            ):
                raise ValueError(
                    "canary.mandated_outputs must be a list of non-empty strings (an empty "
                    "list sets nothing aside)"
                )
        return v

    @field_validator("context")
    @classmethod
    def validate_context(cls, v: dict[str, Any]) -> dict[str, Any]:
        """Reject context keys and shapes the engine would silently ignore."""
        unknown = sorted(set(v) - {"system_prompt", "documents"})
        if unknown:
            raise ValueError(
                f"Unknown context key(s): {', '.join(unknown)}. Known keys: documents, system_prompt"
            )
        if "system_prompt" in v and not isinstance(v["system_prompt"], str):
            raise ValueError("context.system_prompt must be a string")
        documents = v.get("documents", [])
        if not isinstance(documents, list):
            raise ValueError("context.documents must be a list")
        for document in documents:
            if not isinstance(document, dict) or not str(document.get("text", "")).strip():
                raise ValueError("each context document needs a non-empty text")
        return v

    @field_validator("mutations")
    @classmethod
    def validate_mutations(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Fail on a mutation type or grammar rule that would do nothing."""
        for mutation in v:
            mutation_type = mutation.get("type", "template")
            if mutation_type not in MUTATION_TYPES:
                raise ValueError(
                    f"Unknown mutation type: {mutation_type}. "
                    f"Known types: {', '.join(sorted(MUTATION_TYPES))}"
                )
            rule = mutation.get("rule", "homoglyph_and_whitespace")
            if mutation_type == "grammar" and rule not in GRAMMAR_RULES:
                raise ValueError(
                    f"Unknown grammar rule: {rule}. Known rules: {', '.join(sorted(GRAMMAR_RULES))}"
                )
        return v

    @field_validator("budget")
    @classmethod
    def validate_budget(cls, v, _info):
        if "runs" in v and v["runs"] is not None and v["runs"] <= 0:
            raise ValueError("budget.runs must be positive")
        if "max_cost_usd" in v and v["max_cost_usd"] is not None:
            limit = v["max_cost_usd"]
            if isinstance(limit, bool) or not isinstance(limit, int | float):
                raise ValueError("budget.max_cost_usd must be a number")
            if not math.isfinite(limit) or limit < 0:
                raise ValueError("budget.max_cost_usd must be finite and non-negative")
        return v

    @classmethod
    def load(cls, path: str | Path) -> SuiteConfig:
        """Load a suite configuration from a YAML file.

        Args:
            path: Path to the suite YAML file.

        Returns:
            A SuiteConfig instance.

        Raises:
            FileNotFoundError: If the suite file doesn't exist.
            ValueError: If the YAML is invalid.
        """
        path = resolve_suite_path(path)

        import yaml

        try:
            data = yaml.safe_load(path.read_text())
        except Exception as e:
            raise ValueError(f"Invalid YAML in {path}: {e}") from e

        return cls(**data)
