import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { TrendingUp, TrendingDown, Minus, BarChart2, Info } from 'lucide-react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer, Legend, BarChart, Bar } from 'recharts'
import { Card, CardHeader, Button, EmptyState, LoadingState, ErrorState, Tooltip } from '../components/ui'
import { useBenchmark } from '../hooks/useCorrections'
import { useJobs } from '../hooks/useJobs'

const MetricRow = ({ name, before, after, delta }) => {
  const deltaPct = (delta * 100).toFixed(2)
  const positive = delta > 0
  const Icon = delta > 0 ? TrendingUp : delta < 0 ? TrendingDown : Minus
  const color = delta > 0 ? 'text-green-600' : delta < 0 ? 'text-red-600' : 'text-gray-500'
  return (
    <tr className="hover:bg-gray-50">
      <td className="px-4 py-3 text-sm font-medium text-gray-900">{name}</td>
      <td className="px-4 py-3 text-sm text-gray-600 tabular-nums">{(before * 100).toFixed(1)}%</td>
      <td className="px-4 py-3 text-sm text-gray-900 font-semibold tabular-nums">{(after * 100).toFixed(1)}%</td>
      <td className={`px-4 py-3 text-sm font-semibold tabular-nums ${color}`}>
        <span className="flex items-center gap-1">
          <Icon className="w-3.5 h-3.5" aria-hidden="true" />
          {positive ? '+' : ''}{deltaPct}%
        </span>
      </td>
    </tr>
  )
}

export default function Benchmark() {
  const navigate = useNavigate()
  const { jobs, loading: jobsLoading } = useJobs()
  const jobList = Array.isArray(jobs) ? jobs : (jobs?.jobs || [])
  const completedJobs = jobList.filter((j) => j.status === 'completed').slice(0, 5)
  const [selectedJobId, setSelectedJobId] = useState('')
  const activeJob = completedJobs.find((j) => j.id === selectedJobId) || completedJobs[0]
  const { benchmark, loading, error } = useBenchmark(activeJob?.id)

  if (jobsLoading || (loading && activeJob?.id)) return <LoadingState message="Loading benchmark data..." />
  if (error) return <ErrorState message={error} />

  if (!benchmark) {
    return (
      <EmptyState
        icon={BarChart2}
        title="No benchmark data"
        description="Run an analysis job and apply corrections to see before vs after model performance comparison here."
      />
    )
  }

  const budgetData = benchmark.budget_curves || []
  const metricsData = benchmark.metrics_recovery || []

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-gray-900">Benchmark & Impact</h2>
          <p className="text-sm text-gray-500 mt-0.5">
            Downstream model performance before and after applying {benchmark.corrections_applied} label correction{benchmark.corrections_applied !== 1 ? 's' : ''}.
          </p>
          <p className="text-xs text-gray-400 mt-1">
            {benchmark.summary || 'Note: Results are based on empirical cross-validation on available data. Improvements may vary.'}
          </p>
        </div>
        {completedJobs.length > 1 && (
          <select
            value={activeJob?.id || ''}
            onChange={(e) => setSelectedJobId(e.target.value)}
            className="text-sm border border-gray-300 rounded-md px-3 py-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
            aria-label="Select analysis job"
          >
            {completedJobs.map((j) => (
              <option key={j.id} value={j.id}>
                {j.dataset_name} — {new Date(j.completed_at || j.created_at).toLocaleString()}
              </option>
            ))}
          </select>
        )}
      </div>

      {/* Metrics table */}
      <Card padding={false}>
        <div className="px-5 py-4 border-b border-gray-200 flex items-center gap-2">
          <h3 className="text-base font-semibold text-gray-900">Model Performance Comparison</h3>
          <Tooltip content="Evaluated using 5-fold cross-validation on the corrected dataset." side="right">
            <Info className="w-4 h-4 text-gray-400 cursor-help" aria-label="Info" />
          </Tooltip>
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full" aria-label="Before vs after metrics">
            <thead className="bg-gray-50">
              <tr>
                {['Metric', 'Before', 'After', 'Change'].map((h) => (
                  <th key={h} scope="col" className="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100">
              {metricsData.map((m) => <MetricRow key={m.name} {...m} />)}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Budget curves */}
      <Card>
        <CardHeader
          title="Applied Review Recovery vs Random Selection"
          subtitle="Downstream F1 Macro across cumulative reviewed sample subsets vs averaged random draws"
          action={
            <Tooltip content="Evaluated via 3-fold cross-validation at cumulative subsets of your applied corrections vs repeated random draws of the exact same sample count." side="left">
              <Info className="w-4 h-4 text-gray-400 cursor-help" aria-label="Info" />
            </Tooltip>
          }
        />
        <div className="h-64">
          {budgetData.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center gap-3 text-sm text-gray-400">
              <p>No evaluated recovery curve available yet. Apply label corrections in the Review Queue first.</p>
              {activeJob?.id && (
                <Button variant="secondary" size="sm" onClick={() => navigate(`/review/${activeJob.id}`)}>
                  Go to Review Queue
                </Button>
              )}
            </div>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={budgetData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                <XAxis dataKey="budget_pct" tickFormatter={(v) => `${v}%`} tick={{ fontSize: 12 }} label={{ value: 'Review Budget (%)', position: 'insideBottom', offset: -2, fontSize: 11 }} />
                <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 12 }} domain={['auto', 'auto']} />
                <RechartsTooltip formatter={(v, n) => [`${(v * 100).toFixed(1)}%`, n]} />
                <Legend />
                <Line type="monotone" dataKey="priority_f1" name="Priority Review" stroke="#6366f1" strokeWidth={2} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="random_f1" name="Random Review" stroke="#9ca3af" strokeWidth={2} strokeDasharray="5 5" dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>
      </Card>

      {/* Bar chart comparison */}
      <Card>
        <CardHeader title="Metric Improvement" subtitle="Absolute improvement per metric after corrections" />
        <div className="h-52">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={metricsData.map(m => ({ name: m.name, delta: parseFloat((m.delta * 100).toFixed(2)) }))} barSize={40}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
              <XAxis dataKey="name" tick={{ fontSize: 11 }} />
              <YAxis tickFormatter={(v) => `${v}%`} tick={{ fontSize: 12 }} />
              <RechartsTooltip formatter={(v) => [`${v > 0 ? `+${v}` : v}%`, 'Improvement']} />
              <Bar dataKey="delta" fill="#6366f1" radius={[4, 4, 0, 0]} name="Improvement" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  )
}
