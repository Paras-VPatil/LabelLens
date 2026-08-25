import { MOCK_JOBS } from './jobs.js'

const delay = (ms = 600) => new Promise((r) => setTimeout(r, ms))

// Signals are defined dynamically — backend drives the signal list
export const SIGNAL_DEFINITIONS = [
  {
    id: 'signal_a',
    name: 'Model Uncertainty',
    description: 'Measures how uncertain the model is about a label prediction using entropy and confidence margin.',
    weight: 0.30,
  },
  {
    id: 'signal_b',
    name: 'Neighborhood Disagreement',
    description: 'Checks if nearby samples in feature space have conflicting labels (k-NN mismatch).',
    weight: 0.30,
  },
  {
    id: 'signal_c',
    name: 'Ensemble Disagreement',
    description: 'Measures label variance across multiple trained models in an ensemble.',
    weight: 0.25,
  },
  {
    id: 'signal_d',
    name: 'Feature Outlierness',
    description: 'Detects feature-space anomalies using Isolation Forest and Local Outlier Factor.',
    weight: 0.15,
  },
]

export const MOCK_RESULTS = {
  'res-001': {
    id: 'res-001',
    job_id: 'job-001',
    dataset_name: 'Adult Income Census',
    analyzed_at: '2026-08-20T11:08:32Z',
    summary: {
      total_records: 32561,
      suspicious_labels: 1847,
      high_priority: 312,
      medium_priority: 891,
      low_priority: 644,
      health_score: 0.943,
      estimated_correction_impact: 0.034,
      review_pending: 1847,
      corrections_applied: 0,
    },
    signal_definitions: SIGNAL_DEFINITIONS,
    priority_distribution: [
      { label: 'High', count: 312, pct: 16.9 },
      { label: 'Medium', count: 891, pct: 48.2 },
      { label: 'Low', count: 644, pct: 34.9 },
    ],
    signal_distribution: [
      { signal: 'Model Uncertainty', flagged: 1203, pct: 65.1 },
      { signal: 'Neighborhood Disagreement', flagged: 987, pct: 53.4 },
      { signal: 'Ensemble Disagreement', flagged: 765, pct: 41.4 },
      { signal: 'Feature Outlierness', flagged: 432, pct: 23.4 },
    ],
    confidence_buckets: [
      { range: '0–20%', count: 187 },
      { range: '20–40%', count: 342 },
      { range: '40–60%', count: 589 },
      { range: '60–80%', count: 473 },
      { range: '80–100%', count: 256 },
    ],
    label_quality: [
      { name: 'Clean', value: 30714, pct: 94.3 },
      { name: 'Suspicious', value: 1847, pct: 5.7 },
    ],
  },
}

export const getResults = async (jobId) => {
  await delay()
  const job = MOCK_JOBS.find((j) => j.id === jobId)
  const resultId = job?.result_id
  return resultId ? MOCK_RESULTS[resultId] : null
}

export const getSignalDefinitions = async () => { await delay(200); return SIGNAL_DEFINITIONS }
