const delay = (ms = 600) => new Promise((r) => setTimeout(r, ms))

export const MOCK_JOBS = [
  {
    id: 'job-001',
    dataset_id: 'ds-001',
    dataset_name: 'Adult Income Census',
    status: 'completed',
    created_at: '2026-08-20T11:00:00Z',
    completed_at: '2026-08-20T11:08:32Z',
    duration_seconds: 512,
    current_step: null,
    steps: [
      { id: 1, name: 'Dataset Validation', status: 'completed' },
      { id: 2, name: 'Preparing Data', status: 'completed' },
      { id: 3, name: 'Running Baseline Models', status: 'completed' },
      { id: 4, name: 'Computing Signals', status: 'completed' },
      { id: 5, name: 'Calculating Priority Scores', status: 'completed' },
      { id: 6, name: 'Preparing Results', status: 'completed' },
    ],
    result_id: 'res-001',
    error: null,
  },
  {
    id: 'job-002',
    dataset_id: 'ds-002',
    dataset_name: 'Breast Cancer Wisconsin',
    status: 'running',
    created_at: '2026-08-25T19:00:00Z',
    completed_at: null,
    duration_seconds: null,
    current_step: 'Computing Signals',
    progress_pct: 62,
    steps: [
      { id: 1, name: 'Dataset Validation', status: 'completed' },
      { id: 2, name: 'Preparing Data', status: 'completed' },
      { id: 3, name: 'Running Baseline Models', status: 'completed' },
      { id: 4, name: 'Computing Signals', status: 'running' },
      { id: 5, name: 'Calculating Priority Scores', status: 'pending' },
      { id: 6, name: 'Preparing Results', status: 'pending' },
    ],
    result_id: null,
    error: null,
  },
  {
    id: 'job-003',
    dataset_id: 'ds-003',
    dataset_name: 'Wine Quality',
    status: 'failed',
    created_at: '2026-08-24T09:30:00Z',
    completed_at: '2026-08-24T09:32:10Z',
    duration_seconds: 130,
    current_step: null,
    steps: [
      { id: 1, name: 'Dataset Validation', status: 'completed' },
      { id: 2, name: 'Preparing Data', status: 'completed' },
      { id: 3, name: 'Running Baseline Models', status: 'failed' },
      { id: 4, name: 'Computing Signals', status: 'pending' },
      { id: 5, name: 'Calculating Priority Scores', status: 'pending' },
      { id: 6, name: 'Preparing Results', status: 'pending' },
    ],
    result_id: null,
    error: "Insufficient class samples for cross-validation. Ensure each class has at least 10 samples.",
  },
]

export const createJob = async (datasetId) => {
  await delay(800)
  const ds = { 'ds-001': 'Adult Income Census', 'ds-002': 'Breast Cancer Wisconsin', 'ds-003': 'Wine Quality' }
  const newJob = {
    id: `job-${Date.now()}`,
    job_id: `job-${Date.now()}`,
    dataset_id: datasetId,
    dataset_name: ds[datasetId] || 'Custom Uploaded Dataset',
    status: 'running',
    created_at: new Date().toISOString(),
    completed_at: null,
    current_step: 'Running Baseline Models',
    progress_pct: 50,
    steps: [
      { id: 1, name: 'Dataset Validation', status: 'completed' },
      { id: 2, name: 'Preparing Data', status: 'completed' },
      { id: 3, name: 'Running Baseline Models', status: 'running' },
      { id: 4, name: 'Computing Signals', status: 'pending' },
      { id: 5, name: 'Calculating Priority Scores', status: 'pending' },
      { id: 6, name: 'Preparing Results', status: 'pending' },
    ],
    result_id: 'res-001',
    error: null,
  }
  MOCK_JOBS.unshift(newJob)
  return newJob
}

export const getJob = async (jobId) => { await delay(400); return MOCK_JOBS.find((j) => j.id === jobId) || null }
export const listJobs = async () => { await delay(); return MOCK_JOBS }
export const retryJob = async (jobId) => { await delay(600); return { ...MOCK_JOBS.find(j => j.id === jobId), status: 'queued', error: null } }
export const cancelJob = async () => { await delay(400); return { success: true } }
