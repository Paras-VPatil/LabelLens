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
// getQueue/getRecord come from results API (read-only)
const q = USE_MOCK ? mockReviewQueue : realReviewQueue
// all mutations (apply, skip, keep, bulk) come from corrections API
const c = USE_MOCK ? mockCorrections : realCorrections

// Dataset Service
export const datasetService = {
  upload: d.uploadDataset,
  list: d.listDatasets,
  get: d.getDataset,
  delete: d.deleteDataset,
  validate: d.validateDataset,
  profileTarget: d.profileTarget || realDatasets.profileTarget,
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

// Review Queue Service — reads from results API, mutations from corrections API
export const reviewService = {
  getQueue: q.getReviewQueue,
  getRecord: q.getRecord,
  applyCorrection: c.applyCorrection,   // was broken: was using q (results) which has no mutations
  skip: c.skipRecord,                    // fixed: now uses c (corrections)
  keep: c.keepRecord,                    // fixed: now uses c (corrections)
  correctAllHigh: (jobId, priority) => c.correctAllHigh(jobId, priority),
}

// Corrections Service
export const correctionService = {
  list: c.listCorrections,
  getSummary: c.getCorrectionsSummary,
  getBenchmark: c.getBenchmark,
  downloadCorrectedCsv: c.downloadCorrectedCsv, // new: download corrected dataset CSV
}
