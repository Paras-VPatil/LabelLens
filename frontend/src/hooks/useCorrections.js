import { useState, useEffect, useCallback } from 'react'
import { correctionService } from '../services'

export const useCorrections = (jobId) => {
  const [corrections, setCorrections] = useState([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const fetchCorrections = useCallback(async () => {
    if (!jobId) {
      setCorrections([])
      setTotal(0)
      setLoading(false)
      return
    }
    setLoading(true)
    setError(null)
    try {
      const res = await correctionService.list(jobId)
      const list = Array.isArray(res) ? res : (res?.corrections || [])
      const count = typeof res?.total === 'number' ? res.total : list.length
      setCorrections(list)
      setTotal(count)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [jobId])

  useEffect(() => { fetchCorrections() }, [fetchCorrections])

  return { corrections, total, loading, error, refetch: fetchCorrections }
}

export const useBenchmark = (jobId) => {
  const [benchmark, setBenchmark] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    correctionService.getBenchmark(jobId)
      .then(setBenchmark)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false))
  }, [jobId])

  return { benchmark, loading, error }
}
