import React from 'react'

const variants = {
  default: 'bg-gray-100 text-gray-700',
  success: 'bg-green-50 text-green-700 ring-1 ring-green-200',
  warning: 'bg-amber-50 text-amber-700 ring-1 ring-amber-200',
  error: 'bg-red-50 text-red-700 ring-1 ring-red-200',
  info: 'bg-blue-50 text-blue-700 ring-1 ring-blue-200',
  high: 'bg-red-50 text-red-700 ring-1 ring-red-200',
  medium: 'bg-amber-50 text-amber-700 ring-1 ring-amber-200',
  low: 'bg-blue-50 text-blue-700 ring-1 ring-blue-200',
  queued: 'bg-gray-100 text-gray-600',
  running: 'bg-primary-50 text-primary-700 ring-1 ring-primary-200',
  completed: 'bg-green-50 text-green-700 ring-1 ring-green-200',
  failed: 'bg-red-50 text-red-700 ring-1 ring-red-200',
  pending: 'bg-gray-100 text-gray-500',
  corrected: 'bg-green-50 text-green-700 ring-1 ring-green-200',
  skipped: 'bg-gray-100 text-gray-500',
  kept: 'bg-blue-50 text-blue-700 ring-1 ring-blue-200',
  applied: 'bg-green-50 text-green-700 ring-1 ring-green-200',
}

const sizes = {
  sm: 'px-1.5 py-0.5 text-xs',
  md: 'px-2.5 py-1 text-xs',
  lg: 'px-3 py-1 text-sm',
}

export const Badge = ({ children, variant = 'default', size = 'md', className = '' }) => (
  <span
    className={[
      'inline-flex items-center rounded-full font-medium capitalize',
      variants[variant] || variants.default,
      sizes[size],
      className,
    ].join(' ')}
  >
    {children}
  </span>
)

export default Badge
