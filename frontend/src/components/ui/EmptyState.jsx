import React from 'react'

export const EmptyState = ({ icon: Icon, title, description, action, className = '' }) => (
  <div className={['flex flex-col items-center justify-center py-16 px-6 text-center', className].join(' ')}>
    {Icon && (
      <div className="w-12 h-12 bg-gray-100 rounded-full flex items-center justify-center mb-4">
        <Icon className="w-6 h-6 text-gray-400" aria-hidden="true" />
      </div>
    )}
    <h3 className="text-base font-semibold text-gray-900 mb-1">{title}</h3>
    {description && <p className="text-sm text-gray-500 max-w-sm leading-relaxed mb-6">{description}</p>}
    {action && <div>{action}</div>}
  </div>
)

export default EmptyState
