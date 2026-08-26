import apiClient from './client'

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

export const getBenchmark = async (jobId) =>
  apiClient.get(`/api/jobs/${jobId}/benchmark`)

