import React, { useState, useRef, useCallback } from 'react'
import { useNavigate } from 'react-router-dom'
import { Upload, FileText, X, CheckCircle, AlertTriangle, ArrowRight, Settings2, Database, AlertCircle, Loader2 } from 'lucide-react'
import { Button, Card, Badge } from '../components/ui'
import { datasetService, jobService } from '../services'

const ACCEPTED_TYPES = ['.csv', '.parquet', '.pq', '.json', '.jsonl', '.ndjson', '.tsv', '.txt', '.sqlite', '.sqlite3', '.db', '.zip']
const MAX_SIZE_MB = 500

const formatBytes = (bytes) => {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export default function UploadDataset() {
  const [file, setFile] = useState(null)
  const [dragOver, setDragOver] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [stage, setStage] = useState('idle') // idle | uploading | validating | ready | starting | error
  const [dataset, setDataset] = useState(null)
  const [targetColumn, setTargetColumn] = useState('')
  const [taskType, setTaskType] = useState('binary')
  const [classDistribution, setClassDistribution] = useState({})
  const [isProfilingTarget, setIsProfilingTarget] = useState(false)
  const [error, setError] = useState(null)
  const inputRef = useRef(null)
  const navigate = useNavigate()

  const validateFile = (f) => {
    if (!f) return 'Please select a file.'
    const ext = '.' + f.name.split('.').pop().toLowerCase()
    if (!ACCEPTED_TYPES.includes(ext)) return `Unsupported file type. Please upload: ${ACCEPTED_TYPES.join(', ')}`
    if (f.size > MAX_SIZE_MB * 1024 * 1024) return `File size exceeds ${MAX_SIZE_MB} MB limit.`
    return null
  }

  const handleFile = useCallback(async (f) => {
    const err = validateFile(f)
    if (err) { setError(err); return }
    setFile(f)
    setError(null)
    setStage('uploading')
    setUploadProgress(0)
    try {
      const ds = await datasetService.upload(f, setUploadProgress)
      setDataset(ds)
      const detectedTarget = ds.target_column || ''
      setTargetColumn(detectedTarget)
      setTaskType(ds.task_type || (ds.classes?.length > 2 ? 'multiclass' : 'binary'))
      setClassDistribution(ds.class_distribution || {})
      setStage('validating')
      await datasetService.validate(ds.id)
      setStage('ready')
    } catch (e) {
      setError(e.message || 'Upload failed. Please try again.')
      setStage('error')
    }
  }, [])

  const handleTargetColumnChange = async (newCol) => {
    setTargetColumn(newCol)

    // 1. Instant update if precomputed in dataset
    if (dataset?.column_distributions && dataset.column_distributions[newCol]) {
      const preDist = dataset.column_distributions[newCol]
      setClassDistribution(preDist)
      const numCls = Object.keys(preDist).length
      setTaskType(numCls > 2 ? 'multiclass' : 'binary')
    }

    // 2. Fetch fresh dynamic profile from backend API
    if (dataset?.id && newCol) {
      setIsProfilingTarget(true)
      try {
        const prof = await datasetService.profileTarget(dataset.id, newCol)
        if (prof?.class_distribution) {
          setClassDistribution(prof.class_distribution)
          if (prof.task_type) {
            setTaskType(prof.task_type)
          }
        }
      } catch (err) {
        console.warn('Could not profile target column:', err)
      } finally {
        setIsProfilingTarget(false)
      }
    }
  }

  const handleDrop = useCallback((e) => {
    e.preventDefault()
    setDragOver(false)
    const f = e.dataTransfer.files[0]
    if (f) handleFile(f)
  }, [handleFile])

  const handleStartAnalysis = async () => {
    if (!dataset) return
    if (!targetColumn) {
      setError('Please select or confirm a target column before starting analysis.')
      return
    }
    setStage('starting')
    try {
      const job = await jobService.create(
        dataset.id,
        { task_type: taskType },
        targetColumn
      )
      const jobId = job.job_id || job.id
      navigate(`/jobs/${jobId}`)
    } catch (e) {
      setError(e.message || 'Failed to start analysis.')
      setStage('ready')
    }
  }

  const reset = () => {
    setFile(null); setDataset(null); setStage('idle'); setError(null); setUploadProgress(0)
    setTargetColumn('')
    setTaskType('binary')
    setClassDistribution({})
    setIsProfilingTarget(false)
  }

  // Derive all available columns
  const allColumns = dataset ? [
    ...(dataset.numeric_columns || []),
    ...(dataset.categorical_columns || []),
    ...(dataset.target_column && !dataset.numeric_columns?.includes(dataset.target_column) && !dataset.categorical_columns?.includes(dataset.target_column) ? [dataset.target_column] : [])
  ] : []

  return (
    <div className="max-w-2xl mx-auto space-y-6">
      {/* Intro */}
      <div>
        <h2 className="text-xl font-bold text-gray-900">Upload & Configure Dataset</h2>
        <p className="text-sm text-gray-500 mt-1">
          Upload a tabular dataset and verify the target column semantics. LabelLens will audit label quality and construct an actionable review queue.
        </p>
      </div>

      {/* Flow steps */}
      <div className="flex items-center gap-2 text-xs text-gray-500">
        {['Upload', 'Validate', 'Confirm Target & Task', 'Analyze'].map((step, i, arr) => (
          <React.Fragment key={step}>
            <span className={
              (stage === 'ready' && i <= 2) || (stage === 'starting' && i <= 3) || (stage !== 'idle' && i === 0)
                ? 'text-primary-600 font-semibold'
                : ''
            }>
              {step}
            </span>
            {i < arr.length - 1 && <ArrowRight className="w-3 h-3 text-gray-300" />}
          </React.Fragment>
        ))}
      </div>

      {/* Upload zone */}
      {(stage === 'idle' || stage === 'error') && (
        <div
          onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          aria-label="Upload file: drag and drop or click to browse"
          onKeyDown={(e) => e.key === 'Enter' && inputRef.current?.click()}
          className={[
            'border-2 border-dashed rounded-lg p-12 text-center cursor-pointer transition-colors duration-150',
            dragOver
              ? 'border-primary-400 bg-primary-50'
              : 'border-gray-300 hover:border-primary-400 hover:bg-gray-50',
          ].join(' ')}
        >
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPTED_TYPES.join(',')}
            className="hidden"
            onChange={(e) => e.target.files[0] && handleFile(e.target.files[0])}
            aria-label="File input"
          />
          <Upload className="mx-auto h-10 w-10 text-gray-400 mb-4" aria-hidden="true" />
          <p className="text-sm font-medium text-gray-700">Drag and drop your dataset here</p>
          <p className="text-sm text-gray-500 mt-1">or <span className="text-primary-600 font-medium">browse to upload</span></p>
          <p className="text-xs text-gray-400 mt-3">
            Supported formats: CSV, Parquet, JSON, JSONL, SQLite, TSV, Image .zip &nbsp;&bull;&nbsp; Max {MAX_SIZE_MB} MB
          </p>
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="flex items-start gap-3 p-4 bg-red-50 border border-red-200 rounded-lg" role="alert">
          <AlertTriangle className="w-5 h-5 text-red-500 flex-shrink-0 mt-0.5" aria-hidden="true" />
          <div className="flex-1 text-sm text-red-700">{error}</div>
          {stage === 'error' && <button onClick={reset} className="text-red-500 hover:text-red-700"><X className="w-4 h-4" /></button>}
        </div>
      )}

      {/* Progress/status card */}
      {file && stage !== 'idle' && (
        <Card>
          <div className="flex items-start justify-between">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 bg-gray-100 rounded-lg flex items-center justify-center flex-shrink-0">
                <FileText className="w-5 h-5 text-gray-500" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <p className="text-sm font-medium text-gray-900 truncate">{file.name}</p>
                <p className="text-xs text-gray-500">{formatBytes(file.size)}</p>
              </div>
            </div>
            {(stage === 'ready' || stage === 'error') && (
              <button onClick={reset} className="text-gray-400 hover:text-gray-600 ml-4" aria-label="Remove file">
                <X className="w-4 h-4" />
              </button>
            )}
          </div>

          {/* Upload progress */}
          {stage === 'uploading' && (
            <div className="mt-4 space-y-1.5">
              <div className="flex justify-between text-xs text-gray-500">
                <span>Uploading...</span>
                <span>{uploadProgress}%</span>
              </div>
              <div className="w-full bg-gray-200 rounded-full h-1.5" role="progressbar" aria-valuenow={uploadProgress} aria-valuemin={0} aria-valuemax={100}>
                <div
                  className="bg-primary-600 h-1.5 rounded-full transition-all duration-300"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            </div>
          )}

          {/* Validating */}
          {stage === 'validating' && (
            <div className="mt-4 flex items-center gap-2 text-sm text-gray-600">
              <div className="h-4 w-4 border-2 border-primary-600 border-t-transparent rounded-full animate-spin" aria-hidden="true" />
              Validating dataset schema and column profiling...
            </div>
          )}

          {/* Ready & Confirmation Step (T0.4) */}
          {stage === 'ready' && dataset && (
            <div className="mt-5 space-y-5">
              <div className="flex items-center gap-2 text-sm text-green-700 bg-green-50 p-2.5 rounded-lg border border-green-200">
                <CheckCircle className="w-4 h-4 text-green-600" aria-hidden="true" />
                <span>Dataset schema parsed and ready for confirmation</span>
              </div>

              {/* Data Quality Warnings */}
              {dataset.total_missing_cells > 0 && (
                <div className="flex items-start gap-2.5 p-3 bg-amber-50 border border-amber-200 rounded-lg text-xs text-amber-800">
                  <AlertCircle className="w-4 h-4 text-amber-600 mt-0.5 flex-shrink-0" />
                  <div>
                    <span className="font-semibold">Missing data detected: </span>
                    {dataset.total_missing_cells} missing cell(s) across {Object.keys(dataset.missing_values_per_column || {}).length} column(s). Standard imputation will be applied.
                  </div>
                </div>
              )}

              {/* Dataset Profile Metrics */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                <div className="bg-gray-50 border border-gray-100 rounded-lg p-2.5">
                  <p className="text-xs text-gray-500">Rows</p>
                  <p className="text-sm font-semibold text-gray-900 mt-0.5">{dataset.num_rows?.toLocaleString() ?? '—'}</p>
                </div>
                <div className="bg-gray-50 border border-gray-100 rounded-lg p-2.5">
                  <p className="text-xs text-gray-500">Numeric Cols</p>
                  <p className="text-sm font-semibold text-gray-900 mt-0.5">{dataset.numeric_columns?.length ?? 0}</p>
                </div>
                <div className="bg-gray-50 border border-gray-100 rounded-lg p-2.5">
                  <p className="text-xs text-gray-500">Categorical Cols</p>
                  <p className="text-sm font-semibold text-gray-900 mt-0.5">{dataset.categorical_columns?.length ?? 0}</p>
                </div>
                <div className="bg-gray-50 border border-gray-100 rounded-lg p-2.5">
                  <p className="text-xs text-gray-500">Target Classes</p>
                  <p className="text-sm font-semibold text-gray-900 mt-0.5">{Object.keys(classDistribution).length}</p>
                </div>
              </div>

              {/* Target Column & Task Type Confirmation Form */}
              <div className="border border-gray-200 rounded-lg p-4 space-y-4 bg-white">
                <div className="flex items-center gap-2 text-sm font-semibold text-gray-900 border-b border-gray-100 pb-2">
                  <Settings2 className="w-4 h-4 text-primary-600" />
                  Confirm Target Column & Task Semantics
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div>
                    <label htmlFor="target-col-select" className="block text-xs font-medium text-gray-700 mb-1">
                      Target Label Column <span className="text-red-500">*</span>
                    </label>
                    <select
                      id="target-col-select"
                      value={targetColumn}
                      onChange={(e) => handleTargetColumnChange(e.target.value)}
                      className="w-full px-3 py-2 text-sm border border-gray-300 rounded-md focus:outline-none focus:ring-1 focus:ring-primary-500 focus:border-primary-500"
                    >
                      {allColumns.length > 0 ? (
                        allColumns.map((col) => (
                          <option key={col} value={col}>
                            {col} {col === dataset.target_column ? '(Auto-detected)' : ''}
                          </option>
                        ))
                      ) : (
                        <option value={targetColumn || 'target'}>{targetColumn || 'target'}</option>
                      )}
                    </select>
                    <p className="text-xs text-gray-400 mt-1">The column containing the labels to audit.</p>
                  </div>

                  <div>
                    <label htmlFor="task-type-select" className="block text-xs font-medium text-gray-700 mb-1">
                      Task Type
                    </label>
                    <select
                      id="task-type-select"
                      value={taskType}
                      onChange={(e) => setTaskType(e.target.value)}
                      className="w-full px-3 py-2 text-sm border border-gray-300 rounded-md focus:outline-none focus:ring-1 focus:ring-primary-500 focus:border-primary-500"
                    >
                      <option value="binary">Binary Classification</option>
                      <option value="multiclass">Multiclass Classification</option>
                      <option value="regression">Continuous Regression</option>
                    </select>
                    <p className="text-xs text-gray-400 mt-1">Determines baseline model architecture & metrics.</p>
                  </div>
                </div>

                {/* Class distribution preview */}
                {classDistribution && Object.keys(classDistribution).length > 0 && (
                  <div>
                    <div className="flex items-center justify-between mb-1.5">
                      <p className="text-xs font-medium text-gray-700 flex items-center gap-1.5">
                        <span>Class Label Counts for</span>
                        <code className="text-primary-700 font-semibold px-1 py-0.5 bg-primary-50 rounded">{targetColumn}</code>
                        <span className="text-gray-400">({Object.keys(classDistribution).length} unique value{Object.keys(classDistribution).length === 1 ? '' : 's'})</span>
                      </p>
                      {isProfilingTarget && (
                        <span className="text-[11px] text-primary-600 animate-pulse font-medium">Updating...</span>
                      )}
                    </div>

                    {Object.keys(classDistribution).length > 20 && (
                      <p className="text-[11px] text-amber-700 bg-amber-50 border border-amber-200 rounded px-2 py-1 mb-1.5">
                        High cardinality detected ({Object.keys(classDistribution).length} unique values). Showing top 20 frequent labels below. If this is an ID or continuous date/number, consider selecting your actual target category column.
                      </p>
                    )}

                    <div className="flex flex-wrap gap-1.5 max-h-40 overflow-y-auto p-2 bg-gray-50 border border-gray-100 rounded-lg">
                      {Object.entries(classDistribution).slice(0, 20).map(([cls, cnt]) => (
                        <span key={cls} className="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-white border border-gray-200 text-gray-800 shadow-sm">
                          Class <code className="mx-1 text-primary-700 font-bold">{cls || '""'}</code>: {cnt.toLocaleString()}
                        </span>
                      ))}
                      {Object.keys(classDistribution).length > 20 && (
                        <span className="inline-flex items-center px-2 py-0.5 rounded text-xs text-gray-500 italic">
                          +{Object.keys(classDistribution).length - 20} more...
                        </span>
                      )}
                    </div>
                  </div>
                )}
              </div>

              <div className="flex items-center justify-between pt-2">
                <Button
                  onClick={reset}
                  variant="ghost"
                  className="text-gray-500 hover:text-gray-700"
                >
                  Choose Different File
                </Button>
                <Button
                  onClick={handleStartAnalysis}
                  loading={stage === 'starting'}
                  className="w-full sm:w-auto"
                >
                  Confirm & Start Analysis
                </Button>
              </div>
            </div>
          )}
        </Card>
      )}

      {/* Info box */}
      <div className="border border-gray-200 rounded-lg p-4 bg-gray-50">
        <p className="text-xs font-semibold text-gray-600 mb-2">What happens after confirmation?</p>
        <ol className="text-xs text-gray-500 space-y-1 list-decimal list-inside">
          <li>Dataset features are scaled and out-of-fold cross-validated baseline models are trained.</li>
          <li>Five detection signals (Uncertainty, Neighborhood, Ensemble Disagreement, Outlierness, Duplicate Conflicts) are extracted.</li>
          <li>Candidate records are scored via benefit-cost fusion and placed in your Review Queue.</li>
          <li>Immutable dataset version <code className="text-primary-700">D_0</code> is created for audit tracking.</li>
        </ol>
      </div>
    </div>
  )
}
