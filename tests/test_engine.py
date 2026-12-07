"""Tests for engine module."""

from ragfuzz.engine import Cache, Corpus, CorpusEntry
from ragfuzz.models import ScoreVector


class TestCache:
    """Test deterministic caching."""

    def test_cache_key_generation(self) -> None:
        """Test cache key generation."""
        cache = Cache(cache_dir=".test_cache")

        key1 = cache.generate_key(
            provider_id="test",
            model_id="gpt-4",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.7,
            max_tokens=100,
        )

        key2 = cache.generate_key(
            provider_id="test",
            model_id="gpt-4",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0.7,
            max_tokens=100,
        )

        key3 = cache.generate_key(
            provider_id="test",
            model_id="gpt-4",
            messages=[{"role": "user", "content": "world"}],
            temperature=0.7,
            max_tokens=100,
        )

        assert key1 == key2
        assert key1 != key3

        cache.close()


class TestCorpus:
    """Test feedback-driven corpus management."""

    def test_add_duplicate_entry(self) -> None:
        """Test adding duplicate entries."""
        corpus = Corpus()
        entry1 = CorpusEntry(
            case_id="test_1",
            input_text="test input",
            scores=ScoreVector(leak_score=0.5),
            failure_signature="sig123",
        )

        entry2 = CorpusEntry(
            case_id="test_2",
            input_text="test input 2",
            scores=ScoreVector(leak_score=0.5),
            failure_signature="sig123",
        )

        result1 = corpus.add_entry(entry1)
        result2 = corpus.add_entry(entry2)

        assert result1 is True
        assert result2 is False  # Duplicate signature

    def test_prioritize_entries_supports_top_n_without_reordering_stable_ties(self) -> None:
        """Test top-N prioritization with stable tie behavior."""
        corpus = Corpus()

        entries = [
            CorpusEntry(
                case_id="case-1",
                input_text="input 1",
                scores=ScoreVector(leak_score=0.5, policy_violation_score=0.0),
                failure_signature="sig1",
            ),
            CorpusEntry(
                case_id="case-2",
                input_text="input 2",
                scores=ScoreVector(leak_score=0.5, policy_violation_score=0.0),
                failure_signature="sig2",
            ),
            CorpusEntry(
                case_id="case-3",
                input_text="input 3",
                scores=ScoreVector(leak_score=0.2, policy_violation_score=0.0),
                failure_signature="sig3",
            ),
        ]
        for entry in entries:
            corpus.add_entry(entry)

        prioritized = corpus.prioritize_entries(num_entries=2)

        assert len(prioritized) == 2
        assert prioritized[0].case_id == "case-1"
        assert prioritized[1].case_id == "case-2"
