"""Base mutator interface."""

from __future__ import annotations

from typing import Any


class Mutator:
    """Abstract base class for prompt mutators."""

    def __init__(self, name: str, config: dict[str, Any] | None = None):
        """Initialize the mutator.

        Args:
            name: Unique identifier for this mutator.
            config: Optional configuration for the mutator.
        """
        self.name = name
        self.config = config or {}

    async def mutate(self, input_text: str, context: dict[str, Any] | None = None) -> str:
        """Apply a mutation to the input text.

        Args:
            input_text: The input text to mutate.
            context: Optional context for the mutation.

        Returns:
            The mutated text.

        Raises:
            NotImplementedError: If not implemented by subclass.
        """
        raise NotImplementedError
