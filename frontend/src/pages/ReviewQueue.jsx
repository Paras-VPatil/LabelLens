import React, { useState, useMemo, useCallback } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import {
  useReactTable,
  getCoreRowModel,
  getSortedRowModel,
  flexRender,
  getPaginationRowModel,
} from '@tanstack/react-table'
import { Search, ArrowUpDown, ArrowUp, ArrowDown, ChevronLeft, ChevronRight, ListChecks, Filter, Download } from 'lucide-react'
import { Badge, Button, EmptyState, LoadingState, ErrorState, Card, Tooltip } from '../components/ui'
import { useReviewQueue } from '../hooks/useReviewQueue'
import { useJobs } from '../hooks/useJobs'
import { downloadJobCsv } from '../api/jobs'
import RecordReviewDetails from './RecordReviewDetails'

const PRIORITY_OPTIONS = [
  { value: '', label: 'All Priorities' },
  { value: 'high', label: 'High Priority (Mismatches Only)' },
  { value: 'medium', label: 'Medium Priority (Agreed Label)' },
  { value: 'low', label: 'Low Priority' },
]

const STATUS_OPTIONS = [
  { value: '', label: 'All Statuses' },
  { value: 'pending', label: 'Pending' },
  { value: 'corrected', label: 'Corrected' },
  { value: 'skipped', label: 'Skipped' },
  { value: 'kept', label: 'Kept' },
]

const SortIcon = ({ column }) => {
  if (!column.getIsSorted()) return <ArrowUpDown className="w-3.5 h-3.5 text-gray-400" aria-hidden="true" />
  return column.getIsSorted() === 'asc'
    ? <ArrowUp className="w-3.5 h-3.5 text-primary-600" aria-hidden="true" />
    : <ArrowDown className="w-3.5 h-3.5 text-primary-600" aria-hidden="true" />
}

function ReviewTable({ jobId }) {
  const [search, setSearch] = useState('')
  const [priorityFilter, setPriorityFilter] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [page, setPage] = useState(1)
  const [selectedRecord, setSelectedRecord] = useState(null)
  const [isExporting, setIsExporting] = useState(false)
  const [exportError, setExportError] = useState(null)

  const handleExport = async () => {
    setIsExporting(true)
    setExportError(null)
    try {
      await downloadJobCsv(jobId)
    } catch (err) {
      setExportError(err.message || 'Export failed')
    } finally {
      setIsExporting(false)
    }
  }

  const filters = useMemo(() => ({
    search,
    priority: priorityFilter,
    status: statusFilter,
  }), [search, priorityFilter, statusFilter])

  const { records, total, totalPages, loading, error, refetch } = useReviewQueue(jobId, { ...filters, page })

  const columns = useMemo(() => [
    {
      id: 'id',
      header: 'Record ID',
      accessorKey: 'id',
      cell: ({ getValue }) => <span className="font-mono text-xs text-gray-600">{getValue()}</span>,
    },
    {
      id: 'actual_label',
      header: 'Actual Label (Row)',
      accessorFn: (row) => row.actual_label || row.observed_label || row.current_label || '—',
      cell: ({ getValue }) => <span className="text-sm font-semibold text-gray-900">{getValue()}</span>,
    },
    {
      id: 'predicted_label',
      header: 'Predicted Label',
      accessorKey: 'predicted_label',
      cell: ({ row, getValue }) => {
        const pred = getValue() || '—'
        const actual = row.original.actual_label || row.original.observed_label || row.original.current_label
        const isMismatch = actual && pred && actual !== pred
        return (
          <span className={`text-sm ${isMismatch ? 'font-semibold text-primary-700 bg-primary-50 px-1.5 py-0.5 rounded' : 'text-gray-600'}`}>
            {pred}
          </span>
        )
      },
    },
    {
      id: 'confidence',
      header: 'Confidence',
      accessorKey: 'confidence',
      cell: ({ getValue }) => {
        const val = getValue()
        const pct = Math.round((val || 0.5) * 100)
        return (
          <div className="flex items-center gap-2">
            <div className="w-16 bg-gray-200 rounded-full h-1.5" aria-hidden="true">
              <div className="bg-primary-500 h-1.5 rounded-full" style={{ width: `${pct}%` }} />
            </div>
            <span className="text-xs text-gray-600 tabular-nums">{pct}%</span>
          </div>
        )
      },
    },
    {
      id: 'top_signal',
      header: 'Dominant Signal',
      accessorFn: (row) => row.top_signal || (row.signals?.filter((s) => s.flagged)?.[0]?.name) || 'Model Uncertainty',
      cell: ({ row, getValue }) => {
        const val = getValue()
        const expl = row.original.explanation
        return (
          <div className="flex flex-col">
            <span className="text-xs font-medium text-gray-700">{val}</span>
            {expl && (
              <span className="text-[11px] text-gray-400 truncate max-w-xs" title={expl}>
                {expl}
              </span>
            )}
          </div>
        )
      },
    },
    {
      id: 'priority',
      header: 'Priority',
      accessorKey: 'priority',
      cell: ({ getValue }) => {
        const v = getValue() || 'medium'
        return <Badge variant={v}>{v}</Badge>
      },
    },
    {
      id: 'priority_score',
      header: 'Score',
      accessorKey: 'priority_score',
      cell: ({ getValue }) => <span className="text-xs font-mono text-gray-600">{(getValue() || 0).toFixed(3)}</span>,
    },
    {
      id: 'status',
      header: 'Status',
      accessorKey: 'status',
      cell: ({ getValue }) => <Badge variant={getValue() || 'pending'}>{getValue() || 'pending'}</Badge>,
    },
  ], [])

  const table = useReactTable({
    data: records,
    columns,
    manualPagination: true,
    pageCount: totalPages,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  })

  if (error) return <ErrorState message={error} onRetry={refetch} />

  return (
    <div className="space-y-4">
      {/* Filters and Actions */}
      <div className="flex flex-wrap gap-3 items-center justify-between">
        <div className="flex flex-wrap gap-3 items-center flex-1">
          <div className="relative min-w-48 max-w-xs">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400" aria-hidden="true" />
            <input
              type="search"
              placeholder="Search by ID or label..."
              value={search}
              onChange={(e) => { setSearch(e.target.value); setPage(1) }}
              className="w-full pl-9 pr-3 py-2 text-sm border border-gray-300 rounded-md focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
              aria-label="Search records"
            />
          </div>
          <div className="flex items-center gap-2">
            <Filter className="w-4 h-4 text-gray-400" aria-hidden="true" />
            <select
              value={priorityFilter}
              onChange={(e) => { setPriorityFilter(e.target.value); setPage(1) }}
              className="text-sm border border-gray-300 rounded-md px-3 py-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
              aria-label="Filter by priority"
            >
              {PRIORITY_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
            <select
              value={statusFilter}
              onChange={(e) => { setStatusFilter(e.target.value); setPage(1) }}
              className="text-sm border border-gray-300 rounded-md px-3 py-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
              aria-label="Filter by status"
            >
              {STATUS_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
          </div>
          <span className="text-sm text-gray-500">{total.toLocaleString()} records</span>
        </div>

        <div className="flex items-center gap-2">
          {exportError && <span className="text-xs text-red-500">{exportError}</span>}
          <Button
            variant="outline"
            size="sm"
            onClick={handleExport}
            disabled={isExporting}
            leftIcon={<Download className="w-4 h-4" />}>
            {isExporting ? 'Exporting...' : 'Export Cleaned CSV'}
          </Button>
        </div>
      </div>

      {/* Table */}
      <div className="overflow-x-auto rounded-lg border border-gray-200">
        <table className="min-w-full divide-y divide-gray-200" aria-label="Review queue">
          <thead className="bg-gray-50">
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id}>
                {hg.headers.map((header) => (
                  <th
                    key={header.id}
                    scope="col"
                    className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider whitespace-nowrap"
                  >
                    {header.column.getCanSort() ? (
                      <button
                        onClick={header.column.getToggleSortingHandler()}
                        className="flex items-center gap-1.5 hover:text-gray-900 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500 rounded"
                      >
                        {flexRender(header.column.columnDef.header, header.getContext())}
                        <SortIcon column={header.column} />
                      </button>
                    ) : flexRender(header.column.columnDef.header, header.getContext())}
                  </th>
                ))}
              </tr>
            ))}
          </thead>
          <tbody className="bg-white divide-y divide-gray-200">
            {table.getRowModel().rows.length === 0 ? (
              <tr>
                <td colSpan={columns.length} className="px-4 py-8 text-center text-sm text-gray-500">
                  No records match current filters.
                </td>
              </tr>
            ) : (
              table.getRowModel().rows.map((row) => (
                <tr
                  key={row.id}
                  onClick={() => setSelectedRecord(row.original)}
                  className="hover:bg-gray-50 cursor-pointer transition-colors focus:outline-none focus-visible:bg-primary-50"
                  tabIndex={0}
                  role="button"
                  aria-label={`View details for record ${row.original.id}`}
                  onKeyDown={(e) => e.key === 'Enter' && setSelectedRecord(row.original)}
                >
                  {row.getVisibleCells().map((cell) => (
                    <td key={cell.id} className="px-4 py-3 whitespace-nowrap">
                      {flexRender(cell.column.columnDef.cell, cell.getContext())}
                    </td>
                  ))}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      <div className="flex items-center justify-between">
        <p className="text-sm text-gray-500">
          Page {page} of {totalPages}
        </p>
        <div className="flex items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            onClick={() => setPage((p) => Math.max(1, p - 1))}
            disabled={page <= 1}
            leftIcon={<ChevronLeft className="w-4 h-4" />}
          >
            Previous
          </Button>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            disabled={page >= totalPages}
            rightIcon={<ChevronRight className="w-4 h-4" />}
          >
            Next
          </Button>
        </div>
      </div>

      {/* Record detail modal */}
      {selectedRecord && (
        <RecordReviewDetails
          record={selectedRecord}
          jobId={jobId}
          onClose={() => setSelectedRecord(null)}
          onAction={() => { setSelectedRecord(null); refetch() }}
        />
      )}
    </div>
  )
}

function JobPickerForReview({ jobs }) {
  const navigate = useNavigate()
  const jobList = Array.isArray(jobs) ? jobs : (jobs?.jobs || [])
  const completed = jobList.filter((j) => j.status === 'completed')

  if (completed.length === 0) {
    return (
      <EmptyState
        icon={ListChecks}
        title="No completed analyses"
        description="Run an analysis job first before reviewing labels."
        action={<Button onClick={() => navigate('/upload')}>Upload Dataset</Button>}
      />
    )
  }

  return (
    <div className="max-w-2xl mx-auto space-y-4">
      <h2 className="text-xl font-bold text-gray-900">Select an Analysis to Review</h2>
      {completed.map((job) => (
        <Card
          key={job.id}
          className="hover:border-primary-300 cursor-pointer transition-colors"
          onClick={() => navigate(`/review/${job.id}`)}
        >
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm font-semibold text-gray-900">{job.dataset_name}</p>
              <p className="text-xs text-gray-500">{new Date(job.completed_at).toLocaleString()}</p>
            </div>
            <Badge variant="completed">Completed</Badge>
          </div>
        </Card>
      ))}
    </div>
  )
}

export default function ReviewQueue() {
  const { jobId } = useParams()
  const { jobs, loading } = useJobs()

  if (!jobId) {
    if (loading) return <LoadingState />
    return <JobPickerForReview jobs={jobs} />
  }

  return (
    <div className="space-y-4">
      <h2 className="text-xl font-bold text-gray-900">Review Queue</h2>
      <ReviewTable jobId={jobId} />
    </div>
  )
}
