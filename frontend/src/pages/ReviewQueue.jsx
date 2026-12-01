import React, { useState, useMemo, useCallback, useRef, useEffect } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import {
  useReactTable,
  getCoreRowModel,
  getSortedRowModel,
  flexRender,
} from '@tanstack/react-table'
import {
  Search, ArrowUpDown, ArrowUp, ArrowDown,
  ChevronLeft, ChevronRight, ListChecks, Filter,
  Zap, CheckCircle, AlertTriangle, ChevronDown, Download,
} from 'lucide-react'
import { Badge, Button, EmptyState, LoadingState, ErrorState, Card } from '../components/ui'
import { useReviewQueue } from '../hooks/useReviewQueue'
import { useJobs } from '../hooks/useJobs'
import { downloadJobCsv } from '../api/jobs'
import RecordReviewDetails from './RecordReviewDetails'
import { reviewService } from '../services'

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

// Priority color config
const BULK_PRIORITY_CONFIG = {
  high: {
    label: 'High Priority',
    description: 'Correct all pending records where actual ≠ predicted label.',
    btnClass: 'bg-red-600 hover:bg-red-700 text-white border-red-600',
    bannerClass: 'from-red-50 to-orange-50 border-red-200',
    titleClass: 'text-red-800',
    descClass: 'text-red-600',
  },
  medium: {
    label: 'Medium Priority',
    description: 'Correct all pending medium-priority records where actual ≠ predicted label.',
    btnClass: 'bg-amber-500 hover:bg-amber-600 text-white border-amber-500',
    bannerClass: 'from-amber-50 to-yellow-50 border-amber-200',
    titleClass: 'text-amber-800',
    descClass: 'text-amber-700',
  },
}

const SortIcon = ({ column }) => {
  if (!column.getIsSorted()) return <ArrowUpDown className="w-3.5 h-3.5 text-gray-400" aria-hidden="true" />
  return column.getIsSorted() === 'asc'
    ? <ArrowUp className="w-3.5 h-3.5 text-primary-600" aria-hidden="true" />
    : <ArrowDown className="w-3.5 h-3.5 text-primary-600" aria-hidden="true" />
}

// Split-button dropdown for Bulk Auto-Correction
function BulkCorrectionButton({ jobId, onSuccess, disabled }) {
  const [open, setOpen] = useState(false)
  const [selectedPriority, setSelectedPriority] = useState('high')
  const [bulkState, setBulkState] = useState('idle')
  const [bulkMsg, setBulkMsg] = useState('')
  const dropdownRef = useRef(null)

  // Close dropdown on outside click
  useEffect(() => {
    const handle = (e) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target)) setOpen(false)
    }
    document.addEventListener('mousedown', handle)
    return () => document.removeEventListener('mousedown', handle)
  }, [])

  const handleCorrectAll = useCallback(async (priority = selectedPriority) => {
    setOpen(false)
    setBulkState('loading')
    setBulkMsg('')
    try {
      const res = await reviewService.correctAllHigh(jobId, priority)
      setBulkMsg(res?.message || `Corrected ${res?.corrected_count ?? 0} ${priority}-priority record(s).`)
      setBulkState('success')
      onSuccess?.()
    } catch (e) {
      setBulkMsg(e.message || 'Bulk correction failed. Please try again.')
      setBulkState('error')
    }
  }, [jobId, selectedPriority, onSuccess])

  const cfg = BULK_PRIORITY_CONFIG[selectedPriority]

  return (
    <div className="space-y-2">
      {/* Banner */}
      <div className={`flex flex-wrap items-center gap-3 p-3.5 bg-gradient-to-r ${cfg.bannerClass} border rounded-xl`}>
        <div className="flex-1 min-w-0">
          <p className={`text-sm font-semibold ${cfg.titleClass}`}>Bulk Auto-Correction</p>
          <p className={`text-xs ${cfg.descClass} mt-0.5`}>{cfg.description}</p>
        </div>

        {/* Split button */}
        <div className="relative shrink-0" ref={dropdownRef}>
          <div className="flex items-stretch shadow-sm rounded-lg overflow-hidden border border-white/30">
            {/* Main action */}
            <button
              id="bulk-correct-main-btn"
              onClick={() => handleCorrectAll(selectedPriority)}
              disabled={disabled || bulkState === 'loading'}
              className={`flex items-center gap-2 px-4 py-2 text-sm font-semibold transition-colors ${cfg.btnClass} disabled:opacity-60`}
            >
              <Zap className="w-4 h-4" />
              {bulkState === 'loading' ? 'Correcting…' : `Correct All ${cfg.label}`}
            </button>

            {/* Dropdown toggle */}
            <button
              id="bulk-correct-dropdown-btn"
              onClick={() => setOpen((v) => !v)}
              disabled={disabled || bulkState === 'loading'}
              aria-label="Choose priority level"
              className={`flex items-center px-2 py-2 text-sm font-semibold border-l border-white/30 transition-colors ${cfg.btnClass} disabled:opacity-60`}
            >
              <ChevronDown className="w-4 h-4" />
            </button>
          </div>

          {/* Dropdown menu */}
          {open && (
            <div className="absolute z-50 mt-2 right-0 min-w-[230px] bg-white rounded-lg border border-gray-200 shadow-lg overflow-hidden">
              {Object.entries(BULK_PRIORITY_CONFIG).map(([key, config]) => (
                <button
                  key={key}
                  className={`w-full flex items-center gap-3 px-4 py-3 text-sm text-left hover:bg-gray-50 transition-colors ${selectedPriority === key ? 'bg-gray-50 font-semibold' : ''}`}
                  onClick={() => {
                    setSelectedPriority(key)
                    setOpen(false)
                    handleCorrectAll(key)
                  }}
                >
                  <Zap className="w-4 h-4 shrink-0 text-gray-400" />
                  <div>
                    <p className="font-medium text-gray-900">{config.label}</p>
                    <p className="text-xs text-gray-500 mt-0.5">Apply to all pending {key} mismatches</p>
                  </div>
                  {selectedPriority === key && (
                    <CheckCircle className="w-4 h-4 ml-auto text-primary-600 shrink-0" />
                  )}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Result banners */}
      {bulkState === 'success' && (
        <div className="flex items-center gap-3 p-3 bg-green-50 border border-green-200 rounded-lg" role="status">
          <CheckCircle className="w-5 h-5 text-green-500 shrink-0" />
          <p className="text-sm text-green-700">{bulkMsg}</p>
          <button onClick={() => setBulkState('idle')} className="ml-auto text-xs text-green-600 hover:underline">Dismiss</button>
        </div>
      )}
      {bulkState === 'error' && (
        <div className="flex items-center gap-3 p-3 bg-red-50 border border-red-200 rounded-lg" role="alert">
          <AlertTriangle className="w-5 h-5 text-red-500 shrink-0" />
          <p className="text-sm text-red-700">{bulkMsg}</p>
          <button onClick={() => setBulkState('idle')} className="ml-auto text-xs text-red-600 hover:underline">Dismiss</button>
        </div>
      )}
    </div>
  )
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

  // columns — Row # now shows 1-based CSV row number via row_number field
  const columns = useMemo(() => [
    {
      id: 'row_number',
      header: 'Row #',
      accessorKey: 'row_number',
      cell: ({ getValue, row }) => {
        const rowNum = getValue()
        const recId = row.original.id
        return (
          <div className="text-xs">
            <span className="font-mono font-semibold text-gray-800">{rowNum ?? '—'}</span>
            <span className="block text-gray-400 font-mono text-[10px]">{recId}</span>
          </div>
        )
      },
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
        const pct = Math.round((val ?? 0) * 100)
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
      {/* Bulk Auto-Correction split-button */}
      <div className="relative">
        <BulkCorrectionButton jobId={jobId} onSuccess={refetch} disabled={loading} />
      </div>

      {/* Filters and Actions */}
      <div className="flex flex-wrap gap-3 items-center justify-between">
        <div className="flex flex-wrap gap-3 items-center flex-1">
          <div className="relative min-w-48 max-w-xs">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400" aria-hidden="true" />
            <input
              type="search"
              placeholder="Search by row #, record ID, or label..."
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
                  aria-label={`View details for row ${row.original.row_number}`}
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
