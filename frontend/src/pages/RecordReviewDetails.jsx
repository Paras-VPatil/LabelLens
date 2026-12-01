import React, { useState } from 'react'
import { CheckCircle, SkipForward, X, Info, AlertTriangle } from 'lucide-react'
import { Modal, Button, Badge, Tooltip } from '../components/ui'
import { reviewService } from '../services'
import { BASE_URL } from '../api/client'

const SignalBar = ({ signal }) => {
  const pct = Math.round(signal.value * 100)
  const barColor = signal.flagged ? 'bg-red-400' : 'bg-gray-300'
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5">
          <span className="text-sm text-gray-700">{signal.name}</span>
          {signal.flagged && (
            <span className="text-xs text-red-600 font-medium">(flagged)</span>
          )}
        </div>
        <span className="text-xs tabular-nums text-gray-500">{pct}%</span>
      </div>
      <div className="w-full bg-gray-100 rounded-full h-2" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100} role="progressbar" aria-label={`${signal.name} score`}>
        <div className={`${barColor} h-2 rounded-full transition-all`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  )
}

export default function RecordReviewDetails({ record, jobId, onClose, onAction }) {
  const [actionState, setActionState] = useState('idle') // idle | loading | success | error
  const [successMsg, setSuccessMsg] = useState('')
  const [newLabel, setNewLabel] = useState(record.predicted_label)
  const [showCorrectForm, setShowCorrectForm] = useState(false)
  const [errorMsg, setErrorMsg] = useState('')

  const flaggedSignals = record.signals?.filter((s) => s.flagged) || []
  const allSignals = record.signals || []

  const handleAction = async (type) => {
    setActionState('loading')
    setErrorMsg('')
    try {
      if (type === 'correct') {
        await reviewService.applyCorrection(jobId, record.id, { new_label: newLabel, original_label: record.current_label, reason: 'Human review' })
        setSuccessMsg(`Label corrected to "${newLabel}" successfully.`)
      } else if (type === 'keep') {
        await reviewService.keep(jobId, record.id)
        setSuccessMsg('Label kept as-is. Record marked as reviewed.')
      } else if (type === 'skip') {
        await reviewService.skip(jobId, record.id)
        setSuccessMsg('Record skipped for later review.')
      }
      setActionState('success')
    } catch (e) {
      setErrorMsg(e.message || 'Action failed. Please try again.')
      setActionState('error')
    }
  }

  const isLoading = actionState === 'loading'

  return (
    <Modal
      isOpen={true}
      onClose={onClose}
      title={record.row_number != null ? `Row ${record.row_number} — ${record.id}` : `Record ${record.id}`}
      size="lg"
      footer={
        actionState === 'success' ? (
          <Button onClick={onAction}>Done</Button>
        ) : (
          <>
            <Button variant="ghost" onClick={onClose} disabled={isLoading}>Cancel</Button>
            <Button variant="secondary" onClick={() => handleAction('skip')} loading={isLoading} leftIcon={<SkipForward className="w-4 h-4" />}>
              Skip
            </Button>
            <Button variant="secondary" onClick={() => handleAction('keep')} loading={isLoading} leftIcon={<CheckCircle className="w-4 h-4" />}>
              Keep Label
            </Button>
            {!showCorrectForm && (
              <Button onClick={() => setShowCorrectForm(true)} disabled={isLoading}>
                Correct Label
              </Button>
            )}
          </>
        )
      }
    >
      <div className="space-y-5">
        {/* Success */}
        {actionState === 'success' && (
          <div className="flex items-center gap-3 p-4 bg-green-50 border border-green-200 rounded-lg" role="status">
            <CheckCircle className="w-5 h-5 text-green-500 flex-shrink-0" />
            <p className="text-sm text-green-700">{successMsg}</p>
          </div>
        )}

        {/* Error */}
        {actionState === 'error' && (
          <div className="flex items-center gap-3 p-4 bg-red-50 border border-red-200 rounded-lg" role="alert">
            <AlertTriangle className="w-5 h-5 text-red-500 flex-shrink-0" />
            <p className="text-sm text-red-700">{errorMsg}</p>
          </div>
        )}

        {actionState !== 'success' && (
          <>
            {/* Why flagged explanation */}
            <div className="bg-amber-50 border border-amber-200 rounded-lg p-4">
              <p className="text-sm font-semibold text-amber-800 mb-1">Why was this record flagged?</p>
              <p className="text-sm text-amber-700 leading-relaxed">
                {(record.actual_label || record.current_label) !== record.predicted_label ? (
                  <>
                    This record has actual label <span className="font-semibold text-gray-900 bg-amber-100 px-1 rounded">&ldquo;{record.actual_label || record.current_label}&rdquo;</span> in the dataset row, but the ML model predicts <span className="font-semibold text-primary-800 bg-primary-100 px-1 rounded">&ldquo;{record.predicted_label}&rdquo;</span> ({Math.round((record.confidence || 0) * 100)}% confidence).
                    {flaggedSignals.length > 0
                      ? ` ${flaggedSignals.length} quality signal${flaggedSignals.length > 1 ? 's' : ''} (${flaggedSignals.map(s => s.name).join(', ')}) flag this as a potential labeling error.`
                      : ' Multiple quality signals indicate a possible labeling issue.'}
                  </>
                ) : (
                  <>
                    The model prediction agrees with the row label <span className="font-semibold text-gray-900 bg-amber-100 px-1 rounded">&ldquo;{record.actual_label || record.current_label}&rdquo;</span>, but this record was flagged because {flaggedSignals.length > 0 ? `${flaggedSignals.length} quality signal(s) (${flaggedSignals.map(s => s.name).join(', ')})` : 'quality signals'} detected high topological disagreement or anomalous features.
                  </>
                )}
              </p>
            </div>

            {/* Image Sample Preview (for image_zip datasets) */}
            {record.image_url && (
              <div className="border border-gray-200 rounded-lg p-3 bg-gray-50 flex flex-col items-center">
                <p className="text-xs font-semibold uppercase tracking-wider text-gray-500 self-start mb-2">
                  Image Sample Preview
                </p>
                <img
                  src={record.image_url.startsWith('http') ? record.image_url : `${BASE_URL}${record.image_url}`}
                  alt={`Sample ${record.id}`}
                  className="max-h-48 rounded border border-gray-200 object-contain bg-white"
                />
              </div>
            )}

            {/* Labels comparison cards */}
            <div className="grid grid-cols-2 gap-4">
              <div className="border border-gray-200 bg-white rounded-lg p-3.5 shadow-sm">
                <p className="text-xs font-semibold uppercase tracking-wider text-gray-500 mb-1">
                  Actual Label (in Row)
                </p>
                <p className="text-lg font-bold text-gray-900">{record.actual_label || record.current_label || '—'}</p>
                <p className="text-xs text-gray-400 mt-1">Given label in dataset row</p>
              </div>
              <div className="border border-primary-200 bg-primary-50 rounded-lg p-3.5 shadow-sm">
                <p className="text-xs font-semibold uppercase tracking-wider text-primary-700 mb-1">
                  Predicted Label (Model)
                </p>
                <p className="text-lg font-bold text-primary-900">{record.predicted_label || '—'}</p>
                <p className="text-xs text-primary-700 mt-1">
                  {Math.round((record.confidence || 0) * 100)}% prediction confidence
                </p>
              </div>
            </div>

            {/* Priority & Scores summary */}
            <div className="flex items-center gap-3 bg-gray-50 px-3.5 py-2.5 rounded-lg border border-gray-200 text-xs">
              <span className="font-semibold text-gray-700">Review Priority:</span>
              <Badge variant={record.priority_level}>{record.priority_level}</Badge>
              <span className="text-gray-500 font-mono ml-auto">Priority Score: {record.priority_score?.toFixed(3)}</span>
            </div>

            {/* Row Data (Feature values in dataset) */}
            {(() => {
              const rowFeatures = record.row_data || record.feature_preview || {}
              const featureKeys = Object.keys(rowFeatures)
              if (featureKeys.length === 0) return null
              return (
                <div className="border border-gray-200 rounded-lg p-4 bg-gray-50/60">
                  <div className="flex items-center justify-between mb-2.5">
                    <p className="text-sm font-semibold text-gray-900">Row Data (Dataset Feature Values)</p>
                    <span className="text-xs text-gray-500">{featureKeys.length} features</span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 max-h-48 overflow-y-auto pr-1">
                    {featureKeys.map((k) => (
                      <div key={k} className="bg-white border border-gray-200 rounded p-2 text-xs shadow-xs">
                        <p className="text-gray-400 uppercase font-mono tracking-wider truncate text-[10px]" title={k}>
                          {k.replace(/_/g, ' ')}
                        </p>
                        <p className="text-sm font-semibold text-gray-800 mt-0.5 truncate" title={String(rowFeatures[k])}>
                          {String(rowFeatures[k])}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              )
            })()}

            {/* Predicted Class Probabilities Distribution */}
            {record.class_probabilities && Object.keys(record.class_probabilities).length > 0 && (
              <div className="border border-gray-200 rounded-lg p-4">
                <p className="text-sm font-semibold text-gray-900 mb-2.5">
                  Model Prediction Breakdown for this Row
                </p>
                <div className="space-y-2">
                  {Object.entries(record.class_probabilities)
                    .sort((a, b) => b[1] - a[1])
                    .map(([clsName, prob]) => {
                      const pct = Math.round(prob * 100)
                      const isTop = clsName === record.predicted_label
                      return (
                        <div key={clsName} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className={`font-medium ${isTop ? 'text-primary-700 font-bold' : 'text-gray-700'}`}>
                              {clsName} {isTop && '(Top Prediction)'}
                            </span>
                            <span className="tabular-nums font-mono text-gray-600">{pct}%</span>
                          </div>
                          <div className="w-full bg-gray-100 rounded-full h-1.5 overflow-hidden">
                            <div
                              className={`h-1.5 rounded-full ${isTop ? 'bg-primary-600' : 'bg-gray-300'}`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      )
                    })}
                </div>
              </div>
            )}

            {/* Quality Signals */}
            <div>
              <p className="text-sm font-semibold text-gray-800 mb-3">Quality Signal Scores</p>
              <div className="space-y-3">
                {allSignals.map((s) => <SignalBar key={s.id || s.name} signal={s} />)}
              </div>
            </div>

            {/* Correct label form */}
            {showCorrectForm && (
              <div className="border border-primary-200 bg-primary-50/30 rounded-lg p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <p className="text-sm font-semibold text-gray-900">Apply Label Correction</p>
                  <button onClick={() => setShowCorrectForm(false)} className="text-xs text-gray-500 hover:text-gray-700">Cancel</button>
                </div>
                <div>
                  <label htmlFor="new-label" className="block text-xs font-medium text-gray-700 mb-1">
                    Corrected Label
                  </label>
                  <div className="flex gap-2">
                    <input
                      id="new-label"
                      type="text"
                      value={newLabel}
                      onChange={(e) => setNewLabel(e.target.value)}
                      className="flex-1 px-3 py-2 border border-gray-300 rounded-md text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500 bg-white"
                      placeholder="Enter correct label"
                    />
                    {record.predicted_label && record.predicted_label !== newLabel && (
                      <Button
                        variant="secondary"
                        size="sm"
                        onClick={() => setNewLabel(record.predicted_label)}
                        className="text-xs"
                      >
                        Use &ldquo;{record.predicted_label}&rdquo;
                      </Button>
                    )}
                  </div>
                </div>
                <Button onClick={() => handleAction('correct')} loading={isLoading} disabled={!newLabel.trim()}>
                  Confirm Correction
                </Button>
                <p className="text-xs text-gray-500">
                  This correction will be logged for audit and updated in the review queue.
                </p>
              </div>
            )}
          </>
        )}
      </div>
    </Modal>
  )
}
