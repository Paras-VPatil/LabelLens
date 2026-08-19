"""
Tests for Dataset Versioning, Correction Loop, and Downstream Retraining (Week 4).
"""

from labellens.correction.versioning import DatasetVersionManager
from labellens.correction.audit_logger import AuditLogger
from labellens.evaluation.retrainer import DownstreamRetrainer


def test_versioning_and_retraining(clean_arrays):
    X, y = clean_arrays

    # Versioning
    vm = DatasetVersionManager()
    vm.register_version("D_0", X, y)

    corrections = {0: 1 - y[0], 1: 1 - y[1]}
    v1 = vm.apply_corrections("D_0", "D_fixed", corrections, audit_note="Fixed 2 samples")

    assert v1["y"][0] == 1 - y[0]
    assert v1["metadata"]["num_corrections"] == 2

    # Audit logger
    logger = AuditLogger()
    logger.log_action(sample_index=0, original_label=y[0], reviewed_label=1 - y[0], confidence=0.95)
    audit_df = logger.export_to_dataframe()
    assert len(audit_df) == 1

    # Retrainer
    retrainer = DownstreamRetrainer(random_state=42, n_folds=3)
    metrics = retrainer.evaluate_dataset(X, y)
    assert "accuracy" in metrics
    assert "f1_macro" in metrics
