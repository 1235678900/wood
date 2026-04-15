from __future__ import annotations

from statistics import mode, StatisticsError

from sggs.pipeline.evidence import EvidencePacket
from sggs.reviewer.base import BaseReviewer, ReviewDecision, ReviewResult


class MockLLMReviewer(BaseReviewer):
    """Deterministic reviewer for offline runs without API calls."""

    def review(self, packet: EvidencePacket) -> ReviewResult:
        neighbors = packet.retrieved_cases
        if not neighbors:
            return ReviewResult(decision=ReviewDecision.keep, evidence_ids=[], reason="no neighbors; keep initial")

        labels = [str(x.get("label", "")) for x in neighbors if x.get("label") is not None]
        if not labels or packet.initial_prediction is None:
            return ReviewResult(decision=ReviewDecision.keep, evidence_ids=[], reason="insufficient context; keep initial")

        try:
            maj = mode(labels)
        except StatisticsError:
            maj = labels[0]

        if maj == packet.initial_prediction:
            decision = ReviewDecision.keep
            reason = "neighbor majority agrees"
        else:
            # simple directional mapping on A/B/C
            order = ["C", "B", "A"]
            if packet.initial_prediction in order and maj in order:
                decision = ReviewDecision.upgrade if order.index(maj) > order.index(packet.initial_prediction) else ReviewDecision.downgrade
            else:
                decision = ReviewDecision.keep
            reason = f"neighbor majority suggests {maj}"

        evidence_ids = [str(x.get("sample_id", "")) for x in neighbors[:3] if x.get("sample_id")]
        return ReviewResult(decision=decision, evidence_ids=evidence_ids, reason=reason)
