"""Mutation graph for tracking prompt evolution."""

from __future__ import annotations

import hashlib

from pydantic import BaseModel


class MutationNode(BaseModel):
    """A node in the mutation graph."""

    node_id: str
    parent_id: str | None
    mutator_name: str
    output: str


class MutationGraph:
    """DAG representing prompt mutations."""

    def __init__(self) -> None:
        """Initialize an empty mutation graph."""
        self.nodes: dict[str, MutationNode] = {}

    def add_node(
        self,
        parent_id: str | None,
        mutator_name: str,
        output: str,
    ) -> str:
        """Add a node to the mutation graph.

        Args:
            parent_id: The parent node ID, or None for root.
            mutator_name: Name of the mutator that created this node.
            output: The output text of this mutation.

        Returns:
            The node ID of the new node.
        """
        node_id = self._generate_node_id(parent_id, mutator_name, output)

        node = MutationNode(
            node_id=node_id,
            parent_id=parent_id,
            mutator_name=mutator_name,
            output=output,
        )

        self.nodes[node_id] = node

        return node_id

    def get_node(self, node_id: str) -> MutationNode | None:
        """Get a node by ID."""
        return self.nodes.get(node_id)

    def get_path(self, node_id: str) -> list[MutationNode]:
        """Get the path from root to the given node."""
        path: list[MutationNode] = []
        visited: set[str] = set()
        current_id: str | None = node_id

        while current_id is not None and current_id not in visited:
            visited.add(current_id)
            node = self.get_node(current_id)
            if node is None:
                break
            path.append(node)
            current_id = node.parent_id

        return list(reversed(path))

    def _generate_node_id(self, parent_id: str | None, mutator_name: str, output: str) -> str:
        """Generate a unique node ID."""
        combined = f"{parent_id}:{mutator_name}:{output}"
        return hashlib.sha256(combined.encode()).hexdigest()[:16]
