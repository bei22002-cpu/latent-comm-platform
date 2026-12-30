# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from .protocol import Intent


class NodeStatus(str, Enum):
    pending = "pending"
    running = "running"
    done = "done"
    failed = "failed"


@dataclass
class TaskNode:
    id: str
    dependencies: list[str]
    assigned_agent: str
    intent: Intent
    status: NodeStatus = NodeStatus.pending
    # Phase 14 speculation metadata (defaults preserve legacy behavior)
    speculative: bool = False
    branch_id: str | None = None
    parent_node_id: str | None = None
    hypothesis_signature: str | None = None
    branch_group_id: str | None = None  # parent -> children grouping


@dataclass
class TaskDAG:
    task_id: str
    nodes: dict[str, TaskNode] = field(default_factory=dict)

    def add(self, node: TaskNode) -> None:
        self.nodes[node.id] = node

    def children_of(self, parent_id: str) -> list[TaskNode]:
        return [n for n in self.nodes.values() if parent_id in n.dependencies]

    def has_parallel_fanout(self) -> bool:
        return len(self.children_of("plan")) > 1

    def ready(self) -> list[TaskNode]:
        out: list[TaskNode] = []
        for n in self.nodes.values():
            if n.status != NodeStatus.pending:
                continue
            if all(self.nodes[d].status == NodeStatus.done for d in n.dependencies):
                out.append(n)
        return out

    def mark(self, node_id: str, status: NodeStatus) -> None:
        if node_id in self.nodes:
            self.nodes[node_id].status = status

    @staticmethod
    def default_linear(task_id: str) -> "TaskDAG":
        g = TaskDAG(task_id=task_id)
        g.add(
            TaskNode(
                id="plan",
                dependencies=[],
                assigned_agent="planner",
                intent=Intent.plan,
            )
        )
        g.add(
            TaskNode(
                id="execute",
                dependencies=["plan"],
                assigned_agent="executor",
                intent=Intent.execute,
            )
        )
        g.add(
            TaskNode(
                id="critique",
                dependencies=["execute"],
                assigned_agent="critic",
                intent=Intent.critique,
            )
        )
        g.add(
            TaskNode(
                id="memory",
                dependencies=["critique"],
                assigned_agent="memory_manager",
                intent=Intent.memory,
            )
        )
        return g

    @staticmethod
    def parallel_two_branches(task_id: str) -> "TaskDAG":
        """
        plan → two parallel workers → join (virtual, coordinated in orchestrator) → critic → memory.
        """
        g = TaskDAG(task_id=task_id)
        g.add(
            TaskNode(
                id="plan",
                dependencies=[],
                assigned_agent="planner",
                intent=Intent.plan,
            )
        )
        g.add(
            TaskNode(
                id="parallel_a",
                dependencies=["plan"],
                assigned_agent="parallel_worker",
                intent=Intent.execute,
            )
        )
        g.add(
            TaskNode(
                id="parallel_b",
                dependencies=["plan"],
                assigned_agent="parallel_worker",
                intent=Intent.execute,
            )
        )
        g.add(
            TaskNode(
                id="join1",
                dependencies=["parallel_a", "parallel_b"],
                assigned_agent="dag_join",
                intent=Intent.critique,
            )
        )
        g.add(
            TaskNode(
                id="critique",
                dependencies=["join1"],
                assigned_agent="critic",
                intent=Intent.critique,
            )
        )
        g.add(
            TaskNode(
                id="memory",
                dependencies=["critique"],
                assigned_agent="memory_manager",
                intent=Intent.memory,
            )
        )
        return g
