import { useState, useEffect, useCallback } from 'react'
import { datasetService } from '../services'

export const useDatasets = () => {
  const [datasets, setDatasets] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const fetchDatasets = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await datasetService.list()
      const list = Array.isArray(data) ? data : (data?.datasets || [])
      setDatasets(list)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { fetchDatasets() }, [fetchDatasets])

  return { datasets, loading, error, refetch: fetchDatasets }
}
