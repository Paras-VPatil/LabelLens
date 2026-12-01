import React, { useState } from 'react'
import { useParams, useNavigate, Link } from 'react-router-dom'
import { ShieldCheck, AlertTriangle, Activity, TrendingUp, ListChecks, Info, ChevronRight, Download } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer, PieChart, Pie, Cell, Legend } from 'recharts'
import { Card, CardHeader, StatCard, Badge, Button, EmptyState, LoadingState, ErrorState, Tooltip } from '../components/ui'
import { useResults } from '../hooks/useResults'
import { useJobs } from '../hooks/useJobs'
import { downloadJobCsv } from '../api/jobs'

const PRIORITY_COLORS = { High: '#ef4444', Medium: '#f59e0b', Low: '#6366f1' }
const SIGNAL_COLOR = '#6366f1'

function ResultsContent({ results }) {
  const navigate = useNavigate()
  const [isExporting, setIsExporting] = useState(false)
  const [exportError, setExportError] = useState(null)

  const handleExport = async () => {
    setIsExporting(true)
    setExportError(null)
    try {
      await downloadJobCsv(results.job_id)
    } catch (err) {
      setExportError(err.message || 'Export failed')
    } finally {
      setIsExporting(false)
    }
  }

  const totalCount = results.summary?.total_records || results.total_candidates || results.profile?.n_samples || (results.ranked_queue?.length || 0)
  const highCount = results.summary?.high_priority ?? (results.ranked_queue?.filter(r => (r.priority === 'high' || r.priority_level === 'high'))?.length ?? 0)
  const medCount = results.summary?.medium_priority ?? (results.ranked_queue?.filter(r => (r.priority === 'medium' || r.priority_level === 'medium'))?.length ?? 0)
  const lowCount = results.summary?.low_priority ?? (results.ranked_queue?.filter(r => (r.priority === 'low' || r.priority_level === 'low'))?.length ?? Math.max(0, totalCount - highCount - medCount))
  const suspiciousCount = results.summary?.suspicious_labels ?? (highCount + medCount)
  const healthScore = results.summary?.health_score ?? null
  const estImpact = results.summary?.estimated_correction_impact ?? null
  const noiseCi = results.summary?.estimated_noise_rate_ci

  const summary = {
    total_records: totalCount,
    suspicious_labels: suspiciousCount,
    high_priority: highCount,
    medium_priority: medCount,
    low_priority: lowCount,
    health_score: healthScore,
    estimated_correction_impact: estImpact,
    review_pending: results.summary?.review_pending ?? suspiciousCount,
    corrections_applied: results.summary?.corrections_applied ?? 0,
  }

  const priority_distribution = results.priority_distribution || [
    { label: 'High', count: summary.high_priority, pct: totalCount > 0 ? Math.round((summary.high_priority / totalCount) * 100) : 0 },
    { label: 'Medium', count: summary.medium_priority, pct: totalCount > 0 ? Math.round((summary.medium_priority / totalCount) * 100) : 0 },
    { label: 'Low', count: summary.low_priority, pct: totalCount > 0 ? Math.round((summary.low_priority / totalCount) * 100) : 0 },
  ]
  const signal_distribution = results.signal_distribution || []
  const confidence_buckets = (results.confidence_buckets || []).map((b) => ({
    ...b,
    bucket: b.bucket || b.range || '',
  }))
  const signal_definitions = results.signal_definitions || []

  const healthPct = summary.health_score != null ? `${Math.round(summary.health_score * 100)}%` : 'N/A'
  const impactLabel = summary.estimated_correction_impact != null
    ? `+${(summary.estimated_correction_impact * 100).toFixed(1)}%`
    : 'N/A'
  const flaggedPct = ((summary.suspicious_labels / Math.max(1, summary.total_records)) * 100).toFixed(1)
  const ciText = Array.isArray(noiseCi) && noiseCi.length === 2
    ? ` (noise ${(noiseCi[0] * 100).toFixed(1)}%–${(noiseCi[1] * 100).toFixed(1)}% 95% CI)`
    : ''
  const analyzedAt = results.analyzed_at || results.created_at || new Date().toISOString()

  return (
    <div className="space-y-6">
      {/* Summary header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-gray-900">{results.dataset_name}</h2>
          <p className="text-xs text-gray-500 mt-0.5">Analyzed {new Date(analyzedAt).toLocaleString()}</p>
          {exportError && <p className="text-xs text-red-500 mt-1">{exportError}</p>}
        </div>
        <div className="flex items-center gap-3">
          <Button
            variant="outline"
            onClick={handleExport}
            disabled={isExporting}
            leftIcon={<Download className="w-4 h-4" />}>
            {isExporting ? 'Exporting...' : 'Export Cleaned CSV'}
          </Button>
          <Button onClick={() => navigate(`/review/${results.job_id}`)}
            rightIcon={<ChevronRight className="w-4 h-4" />}>
            Review Label Issues
          </Button>
        </div>
      </div>

      {/* Stat cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Dataset Health"
          value={healthPct}
          icon={ShieldCheck}
          subtitle={`${flaggedPct}% flagged${ciText}`}
        />
        <StatCard
          title="Suspicious Labels"
          value={summary.suspicious_labels.toLocaleString()}
          icon={AlertTriangle}
          subtitle={`of ${summary.total_records.toLocaleString()} total records`}
        />
        <StatCard
          title="High Priority"
          value={summary.high_priority.toLocaleString()}
          icon={Activity}
          subtitle="Requires immediate review"
        />
        <StatCard
          title="Est. Impact"
          value={impactLabel}
          icon={TrendingUp}
          subtitle={estImpact != null ? 'Computed benefit heuristic' : 'Not available'}
        />
      </div>

      {/* Charts row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Priority distribution */}
        <Card>
          <CardHeader
            title="Priority Distribution"
            subtitle="Flagged records by review priority"
            action={
              <Tooltip content="Priority is computed as Benefit ÷ Cost. Higher priority records have the greatest expected improvement when corrected." side="left">
                <Info className="w-4 h-4 text-gray-400 cursor-help" />
              </Tooltip>
            }
          />
          <div className="h-48">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={priority_distribution} cx="50%" cy="50%" outerRadius={70} dataKey="count" nameKey="label" paddingAngle={3}>
                  {priority_distribution.map((entry) => (
                    <Cell key={entry.label} fill={PRIORITY_COLORS[entry.label]} />
                  ))}
                </Pie>
                <RechartsTooltip formatter={(v, n) => [v.toLocaleString(), n]} />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </Card>

        {/* Signal distribution */}
        <Card>
          <CardHeader
            title="Signal Contribution"
            subtitle="Records flagged by each quality signal"
            action={
              <Tooltip content="Multiple signals are combined to produce a composite quality score. Each signal captures a different aspect of label noise." side="left">
                <Info className="w-4 h-4 text-gray-400 cursor-help" />
              </Tooltip>
            }
          />
          <div className="h-48">
            {signal_distribution.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-gray-400">Signal distribution data not available.</div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={signal_distribution} layout="vertical" barSize={16}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" horizontal={false} />
                  <XAxis type="number" tick={{ fontSize: 11 }} />
                  <YAxis dataKey="signal" type="category" tick={{ fontSize: 11 }} width={140} />
                  <RechartsTooltip formatter={(v) => [v.toLocaleString(), 'Flagged']} />
                  <Bar dataKey="flagged" fill={SIGNAL_COLOR} radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </Card>
      </div>

      {/* Confidence distribution */}
      <Card>
        <CardHeader
          title="Label Confidence Distribution"
          subtitle="Out-of-fold model confidence across dataset records"
        />
        <div className="h-44">
          {confidence_buckets.length === 0 ? (
            <div className="h-full flex items-center justify-center text-xs text-gray-400">Confidence histogram not available.</div>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={confidence_buckets} barSize={40}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                <XAxis dataKey="bucket" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} />
                <RechartsTooltip />
                <Bar dataKey="count" fill="#6366f1" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>
      </Card>

      {/* Signal definitions */}
      {signal_definitions && signal_definitions.length > 0 && (
        <Card>
          <CardHeader title="Quality Signals Used" subtitle="Signals that contributed to this analysis" />
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {signal_definitions.map((sig) => (
              <div key={sig.id} className="border border-gray-100 rounded-lg p-3 bg-gray-50">
                <div className="flex items-center justify-between mb-1">
                  <p className="text-sm font-semibold text-gray-800">{sig.name}</p>
                  <span className="text-xs text-gray-500">Weight: {Math.round(sig.weight * 100)}%</span>
                </div>
                <p className="text-xs text-gray-500 leading-relaxed">{sig.description}</p>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  )
}

function JobPicker({ jobs }) {
  const navigate = useNavigate()
  const completed = jobs.filter((j) => j.status === 'completed')

  if (completed.length === 0) {
    return (
      <EmptyState
        icon={Activity}
        title="No completed analyses"
        description="Run an analysis job first to see results here."
        action={<Button onClick={() => navigate('/upload')}>Upload Dataset</Button>}
      />
    )
  }

  return (
    <div className="max-w-2xl mx-auto space-y-4">
      <h2 className="text-xl font-bold text-gray-900">Select a Completed Analysis</h2>
      {completed.map((job) => (
        <Link key={job.id} to={`/results/${job.id}`} className="block">
          <Card className="hover:border-primary-300 transition-colors cursor-pointer">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm font-semibold text-gray-900">{job.dataset_name}</p>
                <p className="text-xs text-gray-500">{new Date(job.completed_at).toLocaleString()}</p>
              </div>
              <div className="flex items-center gap-2">
                <Badge variant="completed">Completed</Badge>
                <ChevronRight className="w-4 h-4 text-gray-400" />
              </div>
            </div>
          </Card>
        </Link>
      ))}
    </div>
  )
}

export default function ResultsDashboard() {
  const { jobId } = useParams()
  const { jobs, loading: jobsLoading } = useJobs()
  const { results, loading, error, refetch } = useResults(jobId)

  if (!jobId) {
    if (jobsLoading) return <LoadingState />
    return <JobPicker jobs={jobs} />
  }

  if (loading) return <LoadingState message="Loading analysis results..." />
  if (error) return <ErrorState message={error} onRetry={refetch} />
  if (!results) return <ErrorState title="Results not found" message="The analysis results for this job are not available yet." />

  return <ResultsContent results={results} />
}
