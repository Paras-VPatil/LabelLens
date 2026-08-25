import { useState, useEffect, useCallback } from 'react'
import { reviewService } from '../services'

export const useReviewQueue = (jobId, filters = {}) => {
  const [data, setData] = useState({ records: [], total: 0, totalPages: 1 })
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [page, setPage] = useState(1)
  const PAGE_SIZE = 20

  // Reset to page 1 when filters change
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { setPage(1) }, [JSON.stringify(filters)])

  const fetchQueue = useCallback(async () => {
    if (!jobId) { setLoading(false); return }
    setLoading(true)
    setError(null)
    try {
      const res = await reviewService.getQueue(jobId, { page, pageSize: PAGE_SIZE, ...filters })
      setData(res)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId, page, JSON.stringify(filters)])

  useEffect(() => { fetchQueue() }, [fetchQueue])

  return { ...data, loading, error, page, setPage, refetch: fetchQueue }
}
