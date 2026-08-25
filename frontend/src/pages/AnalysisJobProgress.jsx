import React from 'react'
import { useParams, useNavigate, Link } from 'react-router-dom'
import { CheckCircle, Clock, AlertTriangle, Loader2, RotateCcw, ArrowRight, Play, ChevronRight } from 'lucide-react'
import { Card, CardHeader, Badge, Button, LoadingState, ErrorState, EmptyState } from '../components/ui'
import { useJobs, useJob } from '../hooks/useJobs'
import { jobService } from '../services'

const STEP_STATUS_ICON = {
  completed: <CheckCircle className="w-5 h-5 text-green-500" aria-hidden="true" />,
  running: <Loader2 className="w-5 h-5 text-primary-600 animate-spin" aria-hidden="true" />,
  failed: <AlertTriangle className="w-5 h-5 text-red-500" aria-hidden="true" />,
  pending: <div className="w-5 h-5 rounded-full border-2 border-gray-300" aria-hidden="true" />,
}

function JobDetail({ jobId }) {
  const { job, loading, error, refetch } = useJob(jobId)
  const navigate = useNavigate()
  const [retrying, setRetrying] = React.useState(false)

  const handleRetry = async () => {
    setRetrying(true)
    try {
      await jobService.retry(jobId)
      refetch()
    } finally {
      setRetrying(false)
    }
  }

  if (loading) return <LoadingState message="Loading job status..." />
  if (error) return <ErrorState message={error} onRetry={refetch} />
  if (!job) return <ErrorState title="Job not found" message="This analysis job does not exist." />

  const completedSteps = job.steps?.filter((s) => s.status === 'completed').length || 0
  const totalSteps = job.steps?.length || 0
  const progressPct = job.progress_pct ?? (totalSteps > 0 ? Math.round((completedSteps / totalSteps) * 100) : 0)

  return (
    <div className="max-w-2xl mx-auto space-y-6">
      <Link to="/jobs" className="text-sm text-gray-500 hover:text-primary-600 flex items-center gap-1">
        <ArrowRight className="w-3.5 h-3.5 rotate-180" /> All jobs
      </Link>

      <Card>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-lg font-bold text-gray-900">{job.dataset_name}</h2>
            <p className="text-xs text-gray-500 mt-0.5">Job ID: {job.id}</p>
            <p className="text-xs text-gray-500">{new Date(job.created_at).toLocaleString()}</p>
          </div>
          <Badge variant={job.status} size="lg">{job.status}</Badge>
        </div>

        {/* Progress bar */}
        {['running', 'queued'].includes(job.status) && (
          <div className="mt-4 space-y-1.5">
            <div className="flex justify-between text-xs text-gray-500">
              <span>{job.current_step || 'Queued...'}</span>
              <span>{progressPct}%</span>
            </div>
            <div className="w-full bg-gray-200 rounded-full h-2" role="progressbar" aria-valuenow={progressPct} aria-valuemin={0} aria-valuemax={100}>
              <div
                className="bg-primary-600 h-2 rounded-full transition-all duration-500"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          </div>
        )}

        {/* Steps */}
        {job.steps && (
          <div className="mt-6 space-y-3" role="list" aria-label="Pipeline steps">
            {job.steps.map((step, i) => (
              <div key={step.id} className="flex items-center gap-3" role="listitem">
                {STEP_STATUS_ICON[step.status] || STEP_STATUS_ICON.pending}
                <span
                  className={[
                    'text-sm',
                    step.status === 'completed' ? 'text-gray-700' :
                    step.status === 'running' ? 'text-primary-700 font-medium' :
                    step.status === 'failed' ? 'text-red-600' :
                    'text-gray-400'
                  ].join(' ')}
                >
                  {i + 1}. {step.name}
                </span>
              </div>
            ))}
          </div>
        )}

        {/* Actions */}
        <div className="mt-6 flex flex-wrap gap-3">
          {job.status === 'completed' && (
            <Button onClick={() => navigate(`/results/${job.id}`)} rightIcon={<ChevronRight />}>
              View Results
            </Button>
          )}
          {job.status === 'failed' && (
            <>
              <Button variant="secondary" onClick={handleRetry} loading={retrying} leftIcon={<RotateCcw />}>
                Retry Analysis
              </Button>
              <div className="flex items-start gap-2 text-sm text-red-600 bg-red-50 border border-red-200 rounded-md px-3 py-2 flex-1">
                <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                <span>{job.error || 'Analysis failed unexpectedly.'}</span>
              </div>
            </>
          )}
          {['running', 'queued'].includes(job.status) && (
            <p className="text-xs text-gray-500 flex items-center gap-1.5">
              <Clock className="w-3.5 h-3.5" /> This page automatically refreshes every few seconds.
            </p>
          )}
        </div>
      </Card>
    </div>
  )
}

function JobList() {
  const { jobs, loading, error, refetch } = useJobs()
  const navigate = useNavigate()

  if (loading) return <LoadingState message="Loading analysis jobs..." />
  if (error) return <ErrorState message={error} onRetry={refetch} />

  if (jobs.length === 0) {
    return (
      <EmptyState
        icon={Play}
        title="No analysis jobs yet"
        description="Upload a dataset and start your first analysis to see it here."
        action={
          <Button onClick={() => navigate('/upload')} leftIcon={<ArrowRight className="rotate-180" />}>
            Upload Dataset
          </Button>
        }
      />
    )
  }

  return (
    <div className="max-w-2xl mx-auto space-y-4">
      <h2 className="text-xl font-bold text-gray-900">Analysis Jobs</h2>
      {jobs.map((job) => (
        <Link key={job.id} to={`/jobs/${job.id}`} className="block">
          <Card className="hover:border-primary-300 transition-colors cursor-pointer">
            <div className="flex items-center justify-between">
              <div className="min-w-0">
                <p className="text-sm font-semibold text-gray-900 truncate">{job.dataset_name}</p>
                <p className="text-xs text-gray-500 mt-0.5">{new Date(job.created_at).toLocaleString()}</p>
                {job.current_step && (
                  <p className="text-xs text-primary-600 mt-0.5">Current: {job.current_step}</p>
                )}
              </div>
              <div className="flex items-center gap-3 ml-4">
                <Badge variant={job.status}>{job.status}</Badge>
                <ChevronRight className="w-4 h-4 text-gray-400" />
              </div>
            </div>
          </Card>
        </Link>
      ))}
    </div>
  )
}

export default function AnalysisJobProgress() {
  const { jobId } = useParams()
  return jobId ? <JobDetail jobId={jobId} /> : <JobList />
}
