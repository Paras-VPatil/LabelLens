const delay = (ms = 500) => new Promise((r) => setTimeout(r, ms))

export const MOCK_CORRECTIONS = [
  { id: 'cor-001', record_id: 'rec-00004', original_label: '<=50K', corrected_label: '>50K', corrected_at: '2026-08-20T14:22:00Z', reviewer_id: 'user@labellens.ai', reason: 'Verified boundary label discrepancy', priority_score: 0.942, status: 'applied' },
  { id: 'cor-002', record_id: 'rec-00011', original_label: '>50K', corrected_label: '<=50K', corrected_at: '2026-08-20T14:35:00Z', reviewer_id: 'user@labellens.ai', reason: 'Confirmed label corruption via domain knowledge', priority_score: 0.885, status: 'applied' },
  { id: 'cor-003', record_id: 'rec-00017', original_label: '<=50K', corrected_label: '>50K', corrected_at: '2026-08-20T14:41:00Z', reviewer_id: 'user@labellens.ai', reason: 'Model strongly predicts >50K; neighborhood confirms', priority_score: 0.861, status: 'applied' },
  { id: 'cor-004', record_id: 'rec-00023', original_label: '>50K', corrected_label: '<=50K', corrected_at: '2026-08-20T15:00:00Z', reviewer_id: 'user@labellens.ai', reason: 'Ensemble disagreement; manual review confirmed error', priority_score: 0.794, status: 'applied' },
  { id: 'cor-005', record_id: 'rec-00031', original_label: '<=50K', corrected_label: '>50K', corrected_at: '2026-08-21T09:10:00Z', reviewer_id: 'user@labellens.ai', reason: 'High uncertainty score; feature profile inconsistent', priority_score: 0.751, status: 'applied' },
]

export const listCorrections = async () => { await delay(); return { corrections: MOCK_CORRECTIONS, total: MOCK_CORRECTIONS.length } }
export const getBenchmark = async () => {
  await delay(800)
  return {
    before: { accuracy: 0.851, f1_macro: 0.832, balanced_accuracy: 0.841, auc_roc: 0.897 },
    after: { accuracy: 0.868, f1_macro: 0.851, balanced_accuracy: 0.859, auc_roc: 0.912 },
    corrections_applied: 5,
    budget_curves: [
      { budget_pct: 0, priority_f1: 0.832, random_f1: 0.832 },
      { budget_pct: 5, priority_f1: 0.840, random_f1: 0.834 },
      { budget_pct: 10, priority_f1: 0.849, random_f1: 0.836 },
      { budget_pct: 15, priority_f1: 0.855, random_f1: 0.839 },
      { budget_pct: 20, priority_f1: 0.861, random_f1: 0.841 },
    ],
    metrics_recovery: [
      { name: 'Accuracy', before: 0.851, after: 0.868, delta: 0.017 },
      { name: 'F1 Macro', before: 0.832, after: 0.851, delta: 0.019 },
      { name: 'Balanced Accuracy', before: 0.841, after: 0.859, delta: 0.018 },
      { name: 'AUC-ROC', before: 0.897, after: 0.912, delta: 0.015 },
    ],
  }
}
