import apiClient from './client'

export const getResults = async (jobId) =>
  apiClient.get(`/api/jobs/${jobId}/results`, { params: { summary_only: true } })

export const getReviewQueue = async (jobId, params = {}) =>
  apiClient.get(`/api/jobs/${jobId}/review-queue`, { params })

export const getRecord = async (jobId, recordId) =>
  apiClient.get(`/api/jobs/${jobId}/records/${recordId}`)

export const getSignalDefinitions = async (jobId) =>
  apiClient.get(`/api/jobs/${jobId}/signals`)
