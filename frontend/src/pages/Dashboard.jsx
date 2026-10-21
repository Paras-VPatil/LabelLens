import React from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Database, AlertTriangle, Clock, CheckCircle, BarChart2, Upload, ArrowRight, Play, ChevronRight } from 'lucide-react'
import { PieChart, Pie, Cell, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer, Legend } from 'recharts'
import { StatCard, Card, CardHeader, Badge, EmptyState, LoadingState, ErrorState } from '../components/ui'
import { useJobs } from '../hooks/useJobs'
import { useResults } from '../hooks/useResults'

const PIE_COLORS = ['#6366f1', '#e5e7eb']
const BAR_COLORS = { high: '#ef4444', medium: '#f59e0b', low: '#6366f1' }

// Shows dashboard using the most recently completed job's results
const DashboardContent = ({ jobs }) => {
  const jobList = Array.isArray(jobs) ? jobs : (jobs?.jobs || [])
  const completedJobs = jobList.filter((j) => j.status === 'completed')
  const latestCompleted = completedJobs[0]
  const { results, loading: resultsLoading } = useResults(latestCompleted?.id)

  const runningCount = jobList.filter((j) => j.status === 'running' || j.status === 'queued').length

  const totalRecs = results?.summary?.total_records || results?.total_candidates || results?.profile?.n_samples || (results?.ranked_queue?.length || 0)
  const highRecs = results?.summary?.high_priority ?? (results?.ranked_queue?.filter(r => (r.priority === 'high' || r.priority_level === 'high'))?.length ?? 0)
  const medRecs = results?.summary?.medium_priority ?? (results?.ranked_queue?.filter(r => (r.priority === 'medium' || r.priority_level === 'medium'))?.length ?? 0)
  const lowRecs = results?.summary?.low_priority ?? (results?.ranked_queue?.filter(r => (r.priority === 'low' || r.priority_level === 'low'))?.length ?? Math.max(0, totalRecs - highRecs - medRecs))
  const suspiciousRecs = results?.summary?.suspicious_labels ?? (highRecs + medRecs)

  const summary = results ? {
    total_records: totalRecs,
    suspicious_labels: suspiciousRecs,
    high_priority: highRecs,
    medium_priority: medRecs,
    low_priority: lowRecs,
    review_pending: results.summary?.review_pending ?? suspiciousRecs,
    corrections_applied: results.summary?.corrections_applied ?? 0,
  } : null

  const labelQualityData = summary
    ? [
        { name: 'Clean', value: Math.max(0, (summary.total_records || 0) - (summary.suspicious_labels || 0)) },
        { name: 'Suspicious', value: summary.suspicious_labels || 0 },
      ]
    : []

  const priorityData = summary
    ? [
        { name: 'High', count: summary.high_priority || 0, fill: BAR_COLORS.high },
        { name: 'Medium', count: summary.medium_priority || 0, fill: BAR_COLORS.medium },
        { name: 'Low', count: summary.low_priority || 0, fill: BAR_COLORS.low },
      ]
    : []

  return (
    <div className="space-y-6">
      {/* Welcome */}
      <div>
        <h2 className="text-xl font-bold text-gray-900">Dataset Analysis Overview</h2>
        <p className="text-sm text-gray-500 mt-0.5">
          {latestCompleted
            ? `Showing results for: ${latestCompleted.dataset_name}`
            : 'Upload a dataset to begin label quality analysis.'}
        </p>
      </div>

      {/* Stat cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Total Records"
          value={summary ? summary.total_records.toLocaleString() : '—'}
          icon={Database}
          subtitle={latestCompleted?.dataset_name}
        />
        <StatCard
          title="Potential Issues"
          value={summary ? summary.suspicious_labels.toLocaleString() : '—'}
          icon={AlertTriangle}
          subtitle={summary ? `${((summary.suspicious_labels / summary.total_records) * 100).toFixed(1)}% of records` : 'No analysis yet'}
        />
        <StatCard
          title="Review Pending"
          value={summary ? summary.review_pending.toLocaleString() : '—'}
          icon={Clock}
          subtitle={runningCount > 0 ? `${runningCount} job(s) running` : 'Ready for review'}
        />
        <StatCard
          title="Corrections Applied"
          value={summary ? summary.corrections_applied.toLocaleString() : '—'}
          icon={CheckCircle}
          subtitle="This analysis cycle"
        />
      </div>

      {/* Charts */}
      {results && !resultsLoading && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Pie chart */}
          <Card>
            <CardHeader title="Label Quality Distribution" subtitle="Proportion of clean vs suspicious labels" />
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={labelQualityData}
                    cx="50%"
                    cy="50%"
                    innerRadius={55}
                    outerRadius={80}
                    paddingAngle={3}
                    dataKey="value"
                  >
                    {labelQualityData.map((_, i) => (
                      <Cell key={i} fill={PIE_COLORS[i]} />
                    ))}
                  </Pie>
                  <RechartsTooltip formatter={(v, n) => [v.toLocaleString(), n]} />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </Card>

          {/* Bar chart */}
          <Card>
            <CardHeader title="Priority Distribution" subtitle="Number of flagged records by priority" />
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={priorityData} barSize={40}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                  <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 12 }} />
                  <RechartsTooltip />
                  <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                    {priorityData.map((entry, i) => (
                      <Cell key={i} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      )}

      {/* Recent Jobs */}
      <Card padding={false}>
        <div className="px-5 py-4 border-b border-gray-200 flex items-center justify-between">
          <h3 className="text-base font-semibold text-gray-900">Recent Analysis Jobs</h3>
          <Link to="/jobs" className="text-sm text-primary-600 hover:text-primary-700 font-medium">View all</Link>
        </div>
        <ul>
          {jobs.slice(0, 5).map((job, i) => (
            <li key={job.id} className={i < jobs.length - 1 ? 'border-b border-gray-100' : ''}>
              <Link
                to={`/jobs/${job.id}`}
                className="flex items-center justify-between px-5 py-3.5 hover:bg-gray-50 transition-colors"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <Play className="w-4 h-4 text-gray-400 flex-shrink-0" aria-hidden="true" />
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-gray-900 truncate">{job.dataset_name}</p>
                    <p className="text-xs text-gray-500">{new Date(job.created_at).toLocaleDateString()}</p>
                  </div>
                </div>
                <div className="flex items-center gap-3 ml-4">
                  <Badge variant={job.status}>{job.status}</Badge>
                  <ChevronRight className="w-4 h-4 text-gray-400" aria-hidden="true" />
                </div>
              </Link>
            </li>
          ))}
        </ul>
      </Card>
    </div>
  )
}

export default function Dashboard() {
  const { jobs, loading, error, refetch } = useJobs()
  const navigate = useNavigate()

  if (loading) return <LoadingState message="Loading dashboard..." />
  if (error) return <ErrorState message={error} onRetry={refetch} />

  if (jobs.length === 0) {
    return (
      <EmptyState
        icon={BarChart2}
        title="No analysis yet"
        description="Upload a dataset and run an analysis to see your label quality overview, flagged records, and priority scores here."
        action={
          <button
            onClick={() => navigate('/upload')}
            className="inline-flex items-center gap-2 bg-primary-600 text-white px-4 py-2 rounded-md text-sm font-medium hover:bg-primary-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
          >
            <Upload className="w-4 h-4" /> Upload Dataset
          </button>
        }
      />
    )
  }

  return <DashboardContent jobs={jobs} />
}
