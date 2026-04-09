from __future__ import annotations

from typing import Any

from ..crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode_optimized
from ..protocol import CRPPacket, Intent
from ..task_graph import TaskDAG, TaskNode
from .coordinator import DistributedCoordinator
from .work_unit import CURRENT_WORK_UNIT_BUNDLE, WorkUnit


def join_id_for_branch(dag: TaskDAG, branch_node_id: str) -> str:
    for nid, node in sorted(dag.nodes.items(), key=lambda x: x[0]):
        if branch_node_id in node.dependencies and node.id.startswith("join"):
            return node.id
    return "join1"


class DistributedDAGScheduler:
    """
    Identifies DAG nodes ready for distributed parallel execution and builds :class:`WorkUnit` lists.
    """

    def __init__(self, settings: Any):
        self.settings = settings

    def ready_parallel_workers(self, dag: TaskDAG) -> list[TaskNode]:
        return sorted(
            [n for n in dag.ready() if n.assigned_agent == "parallel_worker"],
            key=lambda x: x.id,
        )

    def build_work_units(self, task_id: str, plan_msg_crp: CRPPacket | None, nodes: list[TaskNode], dag: TaskDAG) -> list[WorkUnit]:
        if plan_msg_crp is None or not plan_msg_crp.atoms:
            raise ValueError("plan_msg_crp required for distributed bytecode")
        bytecode, _meta = compile_atoms_to_bytecode_optimized(list(plan_msg_crp.atoms))
        h = bytecode_sha256(bytecode)
        plan_fp = plan_msg_crp.fingerprint_stable(intent=Intent.plan, task_id=task_id, state_diff=None)
        execution_mode = "vm" if self.settings.use_vm else "engine"
        sandbox = {
            "max_instructions": int(self.settings.vm_max_instructions),
            "timeout_sec": float(self.settings.vm_timeout_sec),
            "max_memory_estimate": int(self.settings.vm_max_memory_estimate),
        }
        out: list[WorkUnit] = []
        typed_emit = getattr(self.settings, "work_unit_emit_typed_contract", False)
        tmeta = dict(CURRENT_WORK_UNIT_BUNDLE) if typed_emit else dict.fromkeys(CURRENT_WORK_UNIT_BUNDLE, "0")
        for node in nodes:
            join_id = join_id_for_branch(dag, node.id)
            out.append(
                WorkUnit(
                    task_id=task_id,
                    node_id=node.id,
                    bytecode_sha256=h,
                    bytecode=bytecode,
                    schema_version=str(self.settings.crp_exec_cache_schema),
                    context_signature=plan_fp,
                    execution_mode=execution_mode,  # type: ignore[arg-type]
                    sandbox=sandbox,
                    retry_count=0,
                    parent={
                        "join_id": join_id,
                        "plan_fp": plan_fp,
                        "dag_schedule": "distributed_parallel",
                    },
                    register_schema_version=tmeta["register_schema_version"],
                    state_schema_version=tmeta["state_schema_version"],
                    bytecode_schema_version=tmeta["bytecode_schema_version"],
                    work_unit_schema_version=tmeta["work_unit_schema_version"],
                )
            )
        return out

    def execute_ready(
        self,
        coordinator: DistributedCoordinator,
        *,
        task_id: str,
        dag: TaskDAG,
        plan_msg_crp: CRPPacket | None,
    ) -> list[dict[str, Any]]:
        nodes = self.ready_parallel_workers(dag)
        if not nodes:
            return []
        units = self.build_work_units(task_id, plan_msg_crp, nodes, dag)
        return coordinator.execute_batch(units)
