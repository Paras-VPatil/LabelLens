import React from 'react'

export const Card = ({ children, className = '', padding = true, ...props }) => (
  <div
    className={['bg-white border border-gray-200 rounded-lg', padding ? 'p-5' : '', className].join(' ')}
    {...props}
  >
    {children}
  </div>
)

export const CardHeader = ({ title, subtitle, action, className = '' }) => (
  <div className={['flex items-start justify-between mb-4', className].join(' ')}>
    <div>
      <h3 className="text-base font-semibold text-gray-900">{title}</h3>
      {subtitle && <p className="text-sm text-gray-500 mt-0.5">{subtitle}</p>}
    </div>
    {action && <div className="ml-4 flex-shrink-0">{action}</div>}
  </div>
)

export default Card
