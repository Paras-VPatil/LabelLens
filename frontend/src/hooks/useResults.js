import { useState, useEffect, useCallback } from 'react'
import { resultsService } from '../services'

export const useResults = (jobId) => {
  const [results, setResults] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const fetchResults = useCallback(async () => {
    if (!jobId) return
    setLoading(true)
    setError(null)
    try {
      const data = await resultsService.get(jobId)
      setResults(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [jobId])

  useEffect(() => { fetchResults() }, [fetchResults])

  return { results, loading, error, refetch: fetchResults }
}
