import React from 'react'
import { TrendingUp, TrendingDown, Minus } from 'lucide-react'

export const StatCard = ({ title, value, subtitle, icon: Icon, trend, trendValue, className = '' }) => {
  const trendColor = trend === 'up' ? 'text-green-600' : trend === 'down' ? 'text-red-600' : 'text-gray-500'
  const TrendIcon = trend === 'up' ? TrendingUp : trend === 'down' ? TrendingDown : Minus

  return (
    <div className={['bg-white border border-gray-200 rounded-lg p-5', className].join(' ')}>
      <div className="flex items-start justify-between">
        <div className="flex-1 min-w-0">
          <p className="text-sm font-medium text-gray-500 truncate">{title}</p>
          <p className="text-2xl font-bold text-gray-900 mt-1 tabular-nums">{value}</p>
          {subtitle && <p className="text-xs text-gray-400 mt-1 truncate">{subtitle}</p>}
          {trendValue && (
            <div className={['flex items-center gap-1 mt-2 text-xs font-medium', trendColor].join(' ')}>
              <TrendIcon className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{trendValue}</span>
            </div>
          )}
        </div>
        {Icon && (
          <div className="w-10 h-10 bg-primary-50 rounded-lg flex items-center justify-center flex-shrink-0 ml-3">
            <Icon className="w-5 h-5 text-primary-600" aria-hidden="true" />
          </div>
        )}
      </div>
    </div>
  )
}

export default StatCard
