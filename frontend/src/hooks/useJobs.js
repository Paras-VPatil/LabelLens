import { useState, useEffect, useCallback } from 'react'
import { jobService } from '../services'

export const useJobs = () => {
  const [jobs, setJobs] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const fetchJobs = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await jobService.list()
      const list = Array.isArray(data) ? data : (data?.jobs || [])
      setJobs(list)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { fetchJobs() }, [fetchJobs])

  return { jobs, loading, error, refetch: fetchJobs }
}

export const useJob = (jobId) => {
  const [job, setJob] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const fetchJob = useCallback(async () => {
    if (!jobId) return
    setLoading(true)
    setError(null)
    try {
      const data = await jobService.get(jobId)
      setJob(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [jobId])

  useEffect(() => { fetchJob() }, [fetchJob])

  // Polling for running/queued jobs
  useEffect(() => {
    if (!job || !['running', 'queued'].includes(job.status)) return
    const interval = setInterval(fetchJob, 3000)
    return () => clearInterval(interval)
  }, [job, fetchJob])

  return { job, loading, error, refetch: fetchJob }
}
