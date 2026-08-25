import React from 'react'

export const Spinner = ({ size = 'md', className = '' }) => {
  const sizeMap = { sm: 'h-4 w-4', md: 'h-6 w-6', lg: 'h-8 w-8' }
  return (
    <svg
      className={['animate-spin text-primary-600', sizeMap[size], className].join(' ')}
      xmlns="http://www.w3.org/2000/svg"
      fill="none"
      viewBox="0 0 24 24"
      aria-hidden="true"
    >
      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
    </svg>
  )
}

export const LoadingState = ({ message = 'Loading...', className = '' }) => (
  <div className={['flex flex-col items-center justify-center py-16 gap-4', className].join(' ')} role="status" aria-label={message}>
    <Spinner size="lg" />
    <p className="text-sm text-gray-500">{message}</p>
  </div>
)

export const SkeletonLine = ({ width = 'full', height = '4' }) => (
  <div className={`h-${height} bg-gray-200 rounded animate-pulse w-${width}`} aria-hidden="true" />
)

export const CardSkeleton = () => (
  <div className="bg-white border border-gray-200 rounded-lg p-5 space-y-3" aria-hidden="true">
    <SkeletonLine width="1/3" />
    <SkeletonLine width="full" />
    <SkeletonLine width="2/3" />
  </div>
)

export default LoadingState
