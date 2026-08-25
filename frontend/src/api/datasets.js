import apiClient from './client'

export const uploadDataset = async (file, onProgress) => {
  const formData = new FormData()
  formData.append('file', file)
  return apiClient.post('/api/datasets/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (e) => {
      if (onProgress && e.total) {
        onProgress(Math.round((e.loaded * 100) / e.total))
      }
    },
  })
}

export const listDatasets = async () => apiClient.get('/api/datasets')

export const getDataset = async (id) => apiClient.get(`/api/datasets/${id}`)

export const deleteDataset = async (id) => apiClient.delete(`/api/datasets/${id}`)

export const validateDataset = async (id) => apiClient.post(`/api/datasets/${id}/validate`)
