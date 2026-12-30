# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

from .crp_types import encode_typed_value_transport


TxnStatus = Literal["open", "committed", "rolled_back", "partial"]


@dataclass
class EffectTransaction:
    txn_id: str
    effects: list[dict[str, Any]] = field(default_factory=list)  # EffectDescriptor dicts
    status: TxnStatus = "open"

    @staticmethod
    def deterministic_txn_id(*, task_id: str, branch_id: str, group: str) -> str:
        blob = encode_typed_value_transport({"task_id": task_id, "branch_id": branch_id, "group": group})
        return hashlib.sha256(blob).hexdigest()

    def add_effect(self, eff: dict[str, Any]) -> None:
        if self.status != "open":
            return
        self.effects.append(dict(eff))

    def commit(self) -> None:
        if self.status != "open":
            return
        self.status = "committed"

    def rollback(self) -> None:
        if self.status != "open":
            return
        self.status = "rolled_back"

