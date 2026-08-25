import React from 'react'
import { AlertTriangle } from 'lucide-react'
import Button from './Button'

export const ErrorState = ({ title = 'Something went wrong', message, onRetry, className = '' }) => (
  <div className={['flex flex-col items-center justify-center py-16 px-6 text-center', className].join(' ')} role="alert">
    <div className="w-12 h-12 bg-red-50 rounded-full flex items-center justify-center mb-4">
      <AlertTriangle className="w-6 h-6 text-red-500" aria-hidden="true" />
    </div>
    <h3 className="text-base font-semibold text-gray-900 mb-1">{title}</h3>
    {message && <p className="text-sm text-gray-500 max-w-sm leading-relaxed mb-6">{message}</p>}
    {onRetry && <Button variant="secondary" onClick={onRetry} size="sm">Try Again</Button>}
  </div>
)

export default ErrorState
