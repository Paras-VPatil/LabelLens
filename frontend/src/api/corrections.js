import apiClient, { BASE_URL } from './client'

export const getReviewQueue = async (jobId, params = {}) =>
  apiClient.get(`/api/jobs/${jobId}/review-queue`, { params })

export const getRecord = async (jobId, recordId) =>
  apiClient.get(`/api/jobs/${jobId}/records/${recordId}`)

export const listCorrections = async (jobId, params = {}) =>
  apiClient.get(`/api/jobs/${jobId}/corrections`, { params })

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
 * Uses fetch directly to get binary content.
 */
export const downloadCorrectedCsv = async (jobId) => {
  const base = BASE_URL || 'http://localhost:8000'
  const response = await fetch(`${base}/api/jobs/${jobId}/download-corrected-csv`)
  if (!response.ok) throw new Error(`Download failed: ${response.statusText}`)
  return response.blob()
}
