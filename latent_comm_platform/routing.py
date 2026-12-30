# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelTier = Literal["small", "medium", "large", "external"]


@dataclass(frozen=True)
class RoutingPolicy:
    """
    Confidence-aware model escalation chain.
    Tiers map to local GGUF paths or external endpoints via settings.
    """

    confidence_floor: float = 0.45
    medium_gate: float = 0.30
    large_gate: float = 0.18

    def tier_for_confidence(self, confidence: float) -> ModelTier:
        if confidence >= self.confidence_floor:
            return "small"
        if confidence >= self.medium_gate:
            return "medium"
        if confidence >= self.large_gate:
            return "large"
        return "external"

    def should_invoke_llm(self, confidence: float, *, human_output: bool) -> bool:
        if human_output:
            return True
        return confidence < self.confidence_floor
