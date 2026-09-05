import React, { useState } from 'react'
import { CheckCircle, SkipForward, X, Info, AlertTriangle } from 'lucide-react'
import { Modal, Button, Badge, Tooltip } from '../components/ui'
import { reviewService } from '../services'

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
      title={`Record ${record.id}`}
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
            {/* Why flagged */}
            <div className="bg-amber-50 border border-amber-200 rounded-lg p-4">
              <p className="text-sm font-semibold text-amber-800 mb-1">Why was this record flagged?</p>
              <p className="text-sm text-amber-700 leading-relaxed">
                This record was flagged because the model strongly predicts
                a different label ("{record.predicted_label}") and
                {flaggedSignals.length > 0
                  ? ` ${flaggedSignals.length} quality signal${flaggedSignals.length > 1 ? 's' : ''} (${flaggedSignals.map(s => s.name).join(', ')}) indicate a possible labeling issue.`
                  : ' multiple quality signals indicate a possible labeling issue.'}
              </p>
            </div>

            {/* Labels */}
            <div className="grid grid-cols-2 gap-4">
              <div className="border border-gray-200 rounded-lg p-3">
                <p className="text-xs text-gray-500 mb-1">Current Label</p>
                <p className="text-base font-bold text-gray-900">{record.current_label}</p>
              </div>
              <div className="border border-primary-200 bg-primary-50 rounded-lg p-3">
                <p className="text-xs text-primary-600 mb-1">Model Prediction</p>
                <p className="text-base font-bold text-primary-800">{record.predicted_label}</p>
                <p className="text-xs text-primary-600 mt-0.5">{Math.round(record.confidence * 100)}% confidence</p>
              </div>
            </div>

            {/* Priority */}
            <div className="flex items-center gap-3">
              <span className="text-sm text-gray-600">Priority:</span>
              <Badge variant={record.priority_level}>{record.priority_level}</Badge>
              <span className="text-sm text-gray-500">(score: {record.priority_score?.toFixed(3)})</span>
            </div>

            {/* Signals */}
            <div>
              <p className="text-sm font-semibold text-gray-800 mb-3">Quality Signal Scores</p>
              <div className="space-y-3">
                {allSignals.map((s) => <SignalBar key={s.id} signal={s} />)}
              </div>
            </div>

            {/* Feature preview */}
            {record.feature_preview && Object.keys(record.feature_preview).length > 0 && (
              <div>
                <p className="text-sm font-semibold text-gray-800 mb-2">Feature Preview</p>
                <div className="grid grid-cols-2 gap-2">
                  {Object.entries(record.feature_preview).map(([k, v]) => (
                    <div key={k} className="bg-gray-50 rounded px-3 py-2">
                      <p className="text-xs text-gray-400 capitalize">{k.replace(/_/g, ' ')}</p>
                      <p className="text-sm font-medium text-gray-800">{String(v)}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Correct label form */}
            {showCorrectForm && (
              <div className="border border-gray-200 rounded-lg p-4 space-y-3">
                <p className="text-sm font-semibold text-gray-800">Apply Label Correction</p>
                <div>
                  <label htmlFor="new-label" className="block text-sm text-gray-600 mb-1">
                    New Label
                  </label>
                  <input
                    id="new-label"
                    type="text"
                    value={newLabel}
                    onChange={(e) => setNewLabel(e.target.value)}
                    className="w-full px-3 py-2 border border-gray-300 rounded-md text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
                  />
                </div>
                <Button onClick={() => handleAction('correct')} loading={isLoading} disabled={!newLabel.trim()}>
                  Confirm Correction
                </Button>
                <p className="text-xs text-gray-500">
                  This correction will be logged for audit and applied to the versioned dataset.
                </p>
              </div>
            )}
          </>
        )}
      </div>
    </Modal>
  )
}
