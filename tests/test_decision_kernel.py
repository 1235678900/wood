from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.core.contracts.evidence import EvidencePacket
from src.core.services.decision_kernel import DecisionKernel
from src.core.services.review_service import ReviewService


def _review_config() -> dict:
    return {
        "review": {
            "confidence_threshold": 0.72,
            "b_grade_priority_enabled": True,
            "drift_threshold": 1.8,
            "boundary_delta_e_margin": 1.2,
            "boundary_tc_margin": 0.8,
            "high_drift_review_ratio": 1.0,
        }
    }


def test_decision_kernel_outputs_normalized_result_for_boundary_sample():
    kernel = DecisionKernel(review_service=ReviewService(_review_config()))
    evidence = EvidencePacket(
        sample_id="SAMPLE-KERNEL-001",
        batch_id="BATCH-KERNEL-001",
        image_path=Path("/tmp/kernel.png"),
        mask_path=Path("/tmp/kernel_mask.png"),
        pred_grade="B",
        pred_confidence=0.68,
        feature_rh=0.45,
        feature_delta_e=10.9,
        feature_tc=4.6,
        model_version_seg="mock-seg-v1",
        model_version_cls="mock-cls-v1",
        segmentation_confidence=0.81,
    )

    decision = kernel.decide(evidence)

    assert decision.review_flag == 1
    assert decision.review_priority >= 90
    assert "b_grade_boundary" in decision.review_reason
    assert decision.review_status == "WAITING_REVIEW"
    assert decision.task_status == "WAITING_REVIEW"

