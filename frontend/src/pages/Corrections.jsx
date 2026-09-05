import React, { useState } from 'react'
import { Search, CheckSquare } from 'lucide-react'
import { Badge, EmptyState, LoadingState, ErrorState } from '../components/ui'
import { useCorrections } from '../hooks/useCorrections'
import { useJobs } from '../hooks/useJobs'

export default function Corrections() {
  const { jobs } = useJobs()
  const jobList = Array.isArray(jobs) ? jobs : (jobs?.jobs || [])
  const completedJobs = jobList.filter((j) => j.status === 'completed')
  const [selectedJobId, setSelectedJobId] = useState('')

  // pick the first completed job by default once jobs load
  const jobId = selectedJobId || completedJobs[0]?.id

  const { corrections, total, loading, error, refetch } = useCorrections(jobId)
  const [search, setSearch] = useState('')

  if (loading && jobId) return <LoadingState message="Loading correction history..." />
  if (error) return <ErrorState message={error} onRetry={refetch} />

  const safeCorrections = Array.isArray(corrections) ? corrections : []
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
        {completedJobs.length > 1 && (
          <select
            value={selectedJobId}
            onChange={(e) => setSelectedJobId(e.target.value)}
            className="text-sm border border-gray-300 rounded-md px-3 py-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
            aria-label="Select job"
          >
            {completedJobs.map((j) => (
              <option key={j.id} value={j.id}>{j.dataset_name} — {new Date(j.completed_at).toLocaleString()}</option>
            ))}
          </select>
        )}
      </div>

      {!jobId ? (
        <EmptyState
          icon={CheckSquare}
          title="No completed analyses"
          description="Complete an analysis job to see correction history."
        />
      ) : safeCorrections.length === 0 ? (
        <EmptyState
          icon={CheckSquare}
          title="No corrections yet"
          description="Once you review and correct label issues, they will appear here with a full audit trail."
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
