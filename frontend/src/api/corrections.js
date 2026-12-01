import apiClient from './client'

export const getReviewQueue = async (jobId, params = {}) =>
  apiClient.get(`/api/jobs/${jobId}/review-queue`, { params })

export const getRecord = async (jobId, recordId) =>
  apiClient.get(`/api/jobs/${jobId}/records/${recordId}`)

export const listCorrections = async (jobId, params = {}) =>
  apiClient.get(`/api/jobs/${jobId}/corrections`, { params })

export const getCorrectionsSummary = async () =>
  apiClient.get('/api/jobs/corrections-summary')

export const applyCorrection = async (jobId, recordId, payload) =>
  apiClient.post(`/api/jobs/${jobId}/records/${recordId}/correct`, payload)

export const skipRecord = async (jobId, recordId) =>
  apiClient.post(`/api/jobs/${jobId}/records/${recordId}/skip`)

export const keepRecord = async (jobId, recordId) =>
  apiClient.post(`/api/jobs/${jobId}/records/${recordId}/keep`)

export const correctAllHigh = async (jobId, priority = 'high') =>
  apiClient.post(`/api/jobs/${jobId}/correct-all-high`, { priority })

export const getBenchmark = async (jobId) =>
  apiClient.get(`/api/jobs/${jobId}/benchmark`)

/**
 * Download corrected dataset CSV as a Blob for saving.
 * Uses axios apiClient (respects BASE_URL and timeout settings).
 */
export const downloadCorrectedCsv = async (jobId) => {
  const blob = await apiClient.get(`/api/jobs/${jobId}/download-corrected-csv`, {
    responseType: 'blob',
  })
  return blob
}
