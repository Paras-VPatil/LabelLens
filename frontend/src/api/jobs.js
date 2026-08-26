import apiClient from './client'

export const createJob = async (datasetId, config = {}) =>
  apiClient.post('/api/jobs', { dataset_id: datasetId, config })

export const getJob = async (jobId) => apiClient.get(`/api/jobs/${jobId}`)

export const listJobs = async (params = {}) => {
  const res = await apiClient.get('/api/jobs', { params })
  return Array.isArray(res) ? res : (res?.jobs || [])
}

export const retryJob = async (jobId) => apiClient.post(`/api/jobs/${jobId}/retry`)

export const cancelJob = async (jobId) => apiClient.post(`/api/jobs/${jobId}/cancel`)
