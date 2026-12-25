"""Tests for providers module."""

from pathlib import Path

import pytest

from ragfuzz.config import Config
from ragfuzz.providers import OpenAICompatProvider
from ragfuzz.utils import close_client, get_async_client, should_trust_env


class TestOpenAICompatProvider:
    """Test OpenAI-compatible provider."""

    @pytest.fixture
    def provider(self) -> OpenAICompatProvider:
        """Create a test provider instance."""
        return OpenAICompatProvider(
            provider_id="test",
            base_url="http://localhost:9999/v1",
            api_key="test-key",
        )

    @pytest.mark.asyncio
    async def test_health_check_failure(self, provider: OpenAICompatProvider) -> None:
        """Test health check with unreachable server."""
        healthy = await provider.health_check()
        assert healthy is False

    @pytest.mark.asyncio
    async def test_shared_http_client_defaults_to_local_first_proxy_behavior(self) -> None:
        """Test local-first HTTP traffic does not inherit shell proxy settings by default."""
        client = get_async_client()

        try:
            assert client.trust_env is False
        finally:
            await close_client()

    @pytest.mark.asyncio
    async def test_shared_http_client_can_opt_into_proxy_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test enterprise environments can opt into proxy-aware HTTP behavior."""
        monkeypatch.setenv("RAGFUZZ_HTTP_TRUST_ENV", "true")
        client = get_async_client()

        try:
            assert should_trust_env() is True
            assert client.trust_env is True
        finally:
            await close_client()


class TestConfig:
    """Test Config class."""

    def test_load_config(self, temp_config: Path) -> None:
        """Test loading configuration from file."""
        config = Config.load(temp_config)

        assert "test" in config.providers
        assert config.providers["test"].type == "openai_compat"
        assert config.default_provider == "test"
        assert config.budget.max_runs == 10

    def test_load_config_reads_run_section_paths(self, tmp_path: Path) -> None:
        """Test generated config shape controls run and cache paths."""
        config_path = tmp_path / "ragfuzz.toml"
        config_path.write_text(
            """[providers.test]
type = "openai_compat"
base_url = "http://localhost:9999/v1"
api_key_env = "TEST_API_KEY"
default_model = "test-model"

[run]
run_dir = "custom-runs"
cache_dir = "custom-cache"
"""
        )

        config = Config.load(config_path)

        assert config.run_dir == "custom-runs"
        assert config.cache_dir == "custom-cache"

    def test_get_nonexistent_provider(self, temp_config: Path) -> None:
        """Test getting a non-existent provider."""
        config = Config.load(temp_config)
        provider = config.get_provider("nonexistent")

        assert provider is None


def test_a_settings_file_from_before_streaming_was_removed_still_opens(tmp_path: Path) -> None:
    path = tmp_path / "ragfuzz.toml"
    path.write_text(
        '[providers.local]\ntype = "openai_compat"\nbase_url = "http://localhost:1/v1"\n'
        'default_model = "m"\nsupports_streaming = true\nsupports_tools = false\n'
    )
    provider = Config.load(path).providers["local"]
    assert (provider.default_model, provider.supports_tools) == ("m", False)
