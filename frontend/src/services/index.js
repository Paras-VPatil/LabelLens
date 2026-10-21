import { USE_MOCK } from '../api/client'

// Datasets
import * as realDatasets from '../api/datasets'
import * as mockDatasets from '../mock/datasets'

// Jobs
import * as realJobs from '../api/jobs'
import * as mockJobs from '../mock/jobs'

// Results
import * as realResults from '../api/results'
import * as mockResults from '../mock/results'

// Review Queue & Corrections
import * as realCorrections from '../api/corrections'
import * as realReviewQueue from '../api/results'
import * as mockReviewQueue from '../mock/reviewQueue'
import * as mockCorrections from '../mock/corrections'

const d = USE_MOCK ? mockDatasets : realDatasets
const j = USE_MOCK ? mockJobs : realJobs
const r = USE_MOCK ? mockResults : realResults
const q = USE_MOCK ? mockReviewQueue : realReviewQueue
const c = USE_MOCK ? mockCorrections : realCorrections

// Dataset Service
export const datasetService = {
  upload: d.uploadDataset,
  list: d.listDatasets,
  get: d.getDataset,
  delete: d.deleteDataset,
  validate: d.validateDataset,
}

// Job Service
export const jobService = {
  create: j.createJob,
  get: j.getJob,
  list: j.listJobs,
  retry: j.retryJob,
  cancel: j.cancelJob,
}

// Results Service
export const resultsService = {
  get: r.getResults,
  getSignalDefinitions: USE_MOCK ? mockResults.getSignalDefinitions : realResults.getSignalDefinitions,
}

// Review Queue Service
export const reviewService = {
  getQueue: q.getReviewQueue,
  getRecord: q.getRecord,
  applyCorrection: q.applyCorrection,
  skip: q.skipRecord,
  keep: q.keepRecord,
}

// Corrections Service
export const correctionService = {
  list: c.listCorrections,
  getBenchmark: c.getBenchmark,
}
