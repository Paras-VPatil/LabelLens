import React, { useState, useRef, useCallback } from 'react'
import { useNavigate } from 'react-router-dom'
import { Upload, FileText, X, CheckCircle, AlertTriangle, ArrowRight } from 'lucide-react'
import { Button, Card, ErrorState } from '../components/ui'
import { datasetService, jobService } from '../services'

const ACCEPTED_TYPES = ['.csv', '.parquet', '.json']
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
      setStage('validating')
      await datasetService.validate(ds.id)
      setStage('ready')
    } catch (e) {
      setError(e.message || 'Upload failed. Please try again.')
      setStage('error')
    }
  }, [])

  const handleDrop = useCallback((e) => {
    e.preventDefault()
    setDragOver(false)
    const f = e.dataTransfer.files[0]
    if (f) handleFile(f)
  }, [handleFile])

  const handleStartAnalysis = async () => {
    if (!dataset) return
    setStage('starting')
    try {
      const job = await jobService.create(dataset.id)
      const jobId = job.job_id || job.id
      navigate(`/jobs/${jobId}`)
    } catch (e) {
      setError(e.message || 'Failed to start analysis.')
      setStage('ready')
    }
  }

  const reset = () => {
    setFile(null); setDataset(null); setStage('idle'); setError(null); setUploadProgress(0)
  }

  return (
    <div className="max-w-2xl mx-auto space-y-6">
      {/* Intro */}
      <div>
        <h2 className="text-xl font-bold text-gray-900">Upload Your Dataset</h2>
        <p className="text-sm text-gray-500 mt-1">
          Upload a tabular dataset to begin label quality analysis. LabelLens will automatically detect
          suspicious labels and prioritize them for review.
        </p>
      </div>

      {/* Flow steps */}
      <div className="flex items-center gap-2 text-xs text-gray-500">
        {['Upload', 'Validate', 'Start Analysis', 'View Progress'].map((step, i, arr) => (
          <React.Fragment key={step}>
            <span className={stage !== 'idle' && i === 0 ? 'text-primary-600 font-medium' : ''}>{step}</span>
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
            Supported formats: CSV, Parquet, JSON &nbsp;&bull;&nbsp; Max {MAX_SIZE_MB} MB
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
              Validating dataset structure...
            </div>
          )}

          {/* Ready */}
          {stage === 'ready' && dataset && (
            <div className="mt-4 space-y-4">
              <div className="flex items-center gap-2 text-sm text-green-700">
                <CheckCircle className="w-4 h-4 text-green-500" aria-hidden="true" />
                Dataset validated successfully
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                {[
                  { label: 'Rows', value: dataset.num_rows?.toLocaleString() },
                  { label: 'Features', value: dataset.num_features },
                  { label: 'Target Column', value: dataset.target_column },
                ].map(({ label, value }) => (
                  <div key={label} className="bg-gray-50 rounded-lg p-3">
                    <p className="text-xs text-gray-500">{label}</p>
                    <p className="text-sm font-semibold text-gray-900 mt-0.5">{value ?? '—'}</p>
                  </div>
                ))}
              </div>
              <Button
                onClick={handleStartAnalysis}
                loading={stage === 'starting'}
                className="w-full sm:w-auto"
              >
                Start Analysis
              </Button>
            </div>
          )}
        </Card>
      )}

      {/* Info box */}
      <div className="border border-gray-200 rounded-lg p-4 bg-gray-50">
        <p className="text-xs font-semibold text-gray-600 mb-2">What happens after upload?</p>
        <ol className="text-xs text-gray-500 space-y-1 list-decimal list-inside">
          <li>LabelLens validates the dataset structure and detects the target column.</li>
          <li>A multi-stage ML analysis pipeline runs in the background.</li>
          <li>Suspicious labels are detected using four complementary quality signals.</li>
          <li>Records are ranked by priority for efficient human review.</li>
        </ol>
      </div>
    </div>
  )
}
