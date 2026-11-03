import apiClient from './client'

export const createJob = async (datasetId, config = {}, targetColumn = null) => {
  const payload = { dataset_id: datasetId, config: config || {} }
  if (targetColumn) {
    payload.target_column = targetColumn
  }
  return apiClient.post('/api/jobs', payload)
}

export const getJob = async (jobId) => apiClient.get(`/api/jobs/${jobId}`)

export const listJobs = async (params = {}) => {
  const res = await apiClient.get('/api/jobs', { params })
  return Array.isArray(res) ? res : (res?.jobs || [])
}

export const retryJob = async (jobId) => apiClient.post(`/api/jobs/${jobId}/retry`)

export const cancelJob = async (jobId) => apiClient.post(`/api/jobs/${jobId}/cancel`)

export const downloadJobCsv = async (jobId, filename = null) => {
  const blob = await apiClient.get(`/api/jobs/${jobId}/export/csv`, { responseType: 'blob' })
  const url = window.URL.createObjectURL(new Blob([blob]))
  const link = document.createElement('a')
  link.href = url
  link.setAttribute('download', filename || `labellens_export_${jobId}.csv`)
  document.body.appendChild(link)
  link.click()
  link.parentNode.removeChild(link)
  window.URL.revokeObjectURL(url)
}
