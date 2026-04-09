from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


CoordinatorRole = Literal["leader", "standby"]


class LeaderStateError(ValueError):
    pass


@dataclass(frozen=True)
class LeaderState:
    coordinator_id: str
    role: CoordinatorRole
    epoch: int
    ownership_path: Path

    @staticmethod
    def ownership_file_for(journal_path: Path) -> Path:
        return Path(str(journal_path) + ".owner.json")

    @classmethod
    def open_or_refuse(
        cls,
        *,
        journal_path: Path,
        coordinator_id: str,
        role: CoordinatorRole,
        epoch: int,
    ) -> LeaderState:
        """
        Consensus-lite single-writer model:
        - leader must own the journal via an ownership marker file created with O_EXCL
        - standby never writes ownership marker
        - ambiguous ownership => deterministic refusal
        """

        jp = Path(journal_path)
        op = cls.ownership_file_for(jp)
        cid = str(coordinator_id)
        ep = int(epoch)
        if role not in ("leader", "standby"):
            raise LeaderStateError("invalid coordinator role")
        if role == "standby":
            return cls(coordinator_id=cid, role="standby", epoch=ep, ownership_path=op)

        # leader: attempt to create ownership marker; refuse if it exists with different owner/epoch.
        op.parent.mkdir(parents=True, exist_ok=True)
        rec = {"coordinator_id": cid, "epoch": ep}
        try:
            fd = os.open(str(op), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                cur = json.loads(op.read_text(encoding="utf-8"))
            except Exception:
                raise LeaderStateError("ambiguous journal ownership")
            if str(cur.get("coordinator_id", "")) != cid or int(cur.get("epoch", -1)) != ep:
                raise LeaderStateError("journal already owned by different coordinator/epoch")
            # same owner => ok
            return cls(coordinator_id=cid, role="leader", epoch=ep, ownership_path=op)
        try:
            os.write(fd, json.dumps(rec, sort_keys=True).encode("utf-8"))
            os.close(fd)
        except Exception:
            try:
                os.close(fd)
            except Exception:
                pass
            raise
        return cls(coordinator_id=cid, role="leader", epoch=ep, ownership_path=op)

    def take_over(self, *, new_epoch: int) -> LeaderState:
        """
        Clean takeover: leader epoch increments and ownership marker rewritten.
        """

        if self.role != "leader":
            raise LeaderStateError("only leader can take over")
        ep = int(new_epoch)
        rec = {"coordinator_id": self.coordinator_id, "epoch": ep}
        self.ownership_path.write_text(json.dumps(rec, sort_keys=True), encoding="utf-8")
        return LeaderState(
            coordinator_id=self.coordinator_id,
            role="leader",
            epoch=ep,
            ownership_path=self.ownership_path,
        )

