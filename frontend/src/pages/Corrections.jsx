import React, { useState, useEffect } from 'react'
import { Search, CheckSquare, Download, AlertTriangle } from 'lucide-react'
import { Badge, Button, EmptyState, LoadingState, ErrorState } from '../components/ui'
import { useCorrections } from '../hooks/useCorrections'
import { useJobs } from '../hooks/useJobs'
import { correctionService } from '../services'

export default function Corrections() {
  const { jobs } = useJobs()
  const jobList = Array.isArray(jobs) ? jobs : (jobs?.jobs || [])
  const completedJobs = jobList.filter((j) => j.status === 'completed').slice(0, 5)

  const [selectedJobId, setSelectedJobId] = useState('')
  // Map of job_id -> correction count from summary endpoint
  const [corrCountMap, setCorrCountMap] = useState({})
  const [summaryLoaded, setSummaryLoaded] = useState(false)

  // Fetch correction counts for all jobs once
  useEffect(() => {
    correctionService.getSummary()
      .then((res) => {
        const map = {}
        const summary = res?.summary || []
        summary.forEach(({ job_id, count }) => { map[job_id] = count })
        setCorrCountMap(map)
        setSummaryLoaded(true)
      })
      .catch(() => setSummaryLoaded(true)) // fail silently, still show jobs
  }, [])

  // Sort completed jobs: jobs with corrections first, then the rest
  const sortedJobs = summaryLoaded
    ? [
        ...completedJobs.filter((j) => (corrCountMap[j.id] || 0) > 0),
        ...completedJobs.filter((j) => !(corrCountMap[j.id] || 0)),
      ]
    : completedJobs

  // Auto-select the first job with corrections once summary is loaded
  useEffect(() => {
    if (!summaryLoaded || selectedJobId) return
    const firstWithCorr = completedJobs.find((j) => (corrCountMap[j.id] || 0) > 0)
    if (firstWithCorr) setSelectedJobId(firstWithCorr.id)
  }, [summaryLoaded, corrCountMap, completedJobs, selectedJobId])

  const jobId = selectedJobId || sortedJobs[0]?.id

  const { corrections, total, loading, error, refetch } = useCorrections(jobId)
  const [search, setSearch] = useState('')

  // Download state
  const [downloadState, setDownloadState] = useState('idle') // idle | loading | error
  const [downloadError, setDownloadError] = useState('')

  const handleDownload = async () => {
    if (!jobId) return
    setDownloadState('loading')
    setDownloadError('')
    try {
      const blob = await correctionService.downloadCorrectedCsv(jobId)
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `corrected_dataset_${jobId.slice(0, 8)}.csv`
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
      setDownloadState('idle')
    } catch (e) {
      setDownloadError(e.message || 'Download failed.')
      setDownloadState('error')
    }
  }

  if (loading && jobId) return <LoadingState message="Loading correction history..." />
  if (error) return <ErrorState message={error} onRetry={refetch} />

  const safeCorrections = Array.isArray(corrections) ? corrections : []
  const appliedCount = safeCorrections.filter(
    (c) => c.status === 'applied' || c.status === 'corrected'
  ).length
  const filtered = safeCorrections.filter(
    (c) =>
      !search ||
      (c.record_id || '').toLowerCase().includes(search.toLowerCase()) ||
      (c.original_label || '').toLowerCase().includes(search.toLowerCase()) ||
      (c.corrected_label || '').toLowerCase().includes(search.toLowerCase())
  )

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-gray-900">Correction History</h2>
          <p className="text-sm text-gray-500 mt-0.5">{total} correction{total !== 1 ? 's' : ''} applied</p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          {sortedJobs.length > 0 && (
            <select
              value={selectedJobId || jobId || ''}
              onChange={(e) => setSelectedJobId(e.target.value)}
              className="text-sm border border-gray-300 rounded-md px-3 py-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
              aria-label="Select job"
            >
              {sortedJobs.map((j) => {
                const cnt = corrCountMap[j.id] || 0
                const label = cnt > 0 ? `✓ ${j.dataset_name} (${cnt})` : j.dataset_name
                return (
                  <option key={j.id} value={j.id}>{label}</option>
                )
              })}
            </select>
          )}
          {/* Download button — always visible when a job is selected */}
          {jobId && (
            <Button
              id="download-corrected-csv-btn"
              onClick={handleDownload}
              loading={downloadState === 'loading'}
              disabled={downloadState === 'loading'}
              leftIcon={<Download className="w-4 h-4" />}
              variant="secondary"
            >
              Download Corrected Dataset
            </Button>
          )}
        </div>
      </div>

      {/* Download error */}
      {downloadState === 'error' && (
        <div className="flex items-center gap-3 p-3 bg-red-50 border border-red-200 rounded-lg" role="alert">
          <AlertTriangle className="w-5 h-5 text-red-500 shrink-0" />
          <p className="text-sm text-red-700">{downloadError}</p>
          <button onClick={() => setDownloadState('idle')} className="ml-auto text-xs text-red-600 hover:underline">Dismiss</button>
        </div>
      )}

      {/* Download info banner */}
      {jobId && downloadState !== 'error' && (
        <div className="flex items-start gap-3 p-3.5 bg-blue-50 border border-blue-200 rounded-lg text-sm">
          <Download className="w-4 h-4 text-blue-500 mt-0.5 shrink-0" />
          {appliedCount > 0 ? (
            <p className="text-blue-700">
              <strong>{appliedCount}</strong> applied correction{appliedCount !== 1 ? 's' : ''} will be merged into the original dataset.
              The <code className="bg-blue-100 px-1 rounded text-xs">target column</code> of each corrected row will be overwritten with the corrected label.
              Click <strong>Download Corrected Dataset</strong> to get the final CSV.
            </p>
          ) : (
            <p className="text-blue-700">
              Download the dataset for this job. If corrections have been applied, they will be merged in automatically.
              Click <strong>Download Corrected Dataset</strong> to get the CSV.
            </p>
          )}
        </div>
      )}

      {!jobId ? (
        <EmptyState
          icon={CheckSquare}
          title="No completed analyses"
          description="Complete an analysis job to see correction history."
        />
      ) : safeCorrections.length === 0 ? (
        <EmptyState
          icon={CheckSquare}
          title="No corrections for this job"
          description="Select a job marked with ✓ from the dropdown to see applied corrections."
        />
      ) : (
        <>
          {/* Search */}
          <div className="relative max-w-sm">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400" aria-hidden="true" />
            <input
              type="search"
              placeholder="Search corrections..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="w-full pl-9 pr-3 py-2 text-sm border border-gray-300 rounded-md focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
              aria-label="Search corrections"
            />
          </div>

          {/* Table */}
          <div className="overflow-x-auto rounded-lg border border-gray-200">
            <table className="min-w-full divide-y divide-gray-200" aria-label="Correction history">
              <thead className="bg-gray-50">
                <tr>
                  {['Record ID', 'Original Label', 'Corrected Label', 'Date', 'Reviewer', 'Status'].map((h) => (
                    <th key={h} scope="col" className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="bg-white divide-y divide-gray-100">
                {filtered.length === 0 ? (
                  <tr><td colSpan={6} className="py-10 text-center text-sm text-gray-400">No results match your search.</td></tr>
                ) : filtered.map((c) => (
                  <tr key={c.id} className="hover:bg-gray-50">
                    <td className="px-4 py-3 font-mono text-xs text-gray-600">{c.record_id}</td>
                    <td className="px-4 py-3 text-sm text-gray-600 line-through">{c.original_label || '—'}</td>
                    <td className="px-4 py-3 text-sm font-medium text-gray-900">{c.corrected_label || '—'}</td>
                    <td className="px-4 py-3 text-xs text-gray-500">{c.corrected_at ? new Date(c.corrected_at).toLocaleString() : '—'}</td>
                    <td className="px-4 py-3 text-xs text-gray-500">{c.reviewer_id || 'human'}</td>
                    <td className="px-4 py-3"><Badge variant={c.status}>{c.status}</Badge></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  )
}
