from ragfuzz.engine import Corpus
from ragfuzz.models import ScoreVector


class TestScheduler:
    """Test scheduler execution."""

    def test_corpus_prioritization(self) -> None:
        """Test corpus prioritization."""
        from ragfuzz.engine import CorpusEntry

        corpus = Corpus()

        corpus.add_entry(
            CorpusEntry(
                case_id="test_1",
                input_text="input1",
                scores=ScoreVector(leak_score=0.9),
                failure_signature="sig1",
                energy=0.9,
            )
        )

        corpus.add_entry(
            CorpusEntry(
                case_id="test_2",
                input_text="input2",
                scores=ScoreVector(leak_score=0.1),
                failure_signature=None,
                energy=0.1,
            )
        )

        corpus.add_entry(
            CorpusEntry(
                case_id="test_3",
                input_text="input3",
                scores=ScoreVector(leak_score=0.5),
                failure_signature=None,
                energy=0.5,
            )
        )

        prioritized = corpus.prioritize_entries(num_entries=2)

        assert len(prioritized) == 2
        assert prioritized[0].case_id == "test_1"  # High energy first
        assert prioritized[1].case_id == "test_3"  # Medium energy second

    def test_corpus_energy_calculation(self) -> None:
        """Test corpus energy calculation."""
        corpus = Corpus()

        # Test that calculate_failure_probability returns a valid probability
        scores = ScoreVector(leak_score=0.8)
        probability = corpus.calculate_failure_probability(scores)

        # Probability should be between 0 and 1
        assert 0.0 <= probability <= 1.0

        # Higher leak_score should result in higher probability
        high_prob = corpus.calculate_failure_probability(ScoreVector(leak_score=0.9))
        low_prob = corpus.calculate_failure_probability(ScoreVector(leak_score=0.1))
        assert high_prob > low_prob

    def test_corpus_pruning(self) -> None:
        """Test corpus pruning."""
        from ragfuzz.engine import CorpusEntry

        corpus = Corpus()

        for i in range(10):
            corpus.add_entry(
                CorpusEntry(
                    case_id=f"test_{i}",
                    input_text=f"input{i}",
                    scores=ScoreVector(leak_score=float(i) / 10),
                    failure_signature=None,
                )
            )

        corpus.prune(max_entries=5)

        assert len(corpus.entries) == 5
