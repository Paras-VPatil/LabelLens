import React, { useState } from 'react'
import { NavLink } from 'react-router-dom'
import {
  LayoutDashboard,
  Upload,
  Play,
  BarChart2,
  ListChecks,
  CheckSquare,
  TrendingUp,
  ChevronLeft,
  ChevronRight,
  Scan,
} from 'lucide-react'

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/upload', label: 'Upload Dataset', icon: Upload },
  { to: '/jobs', label: 'Analysis Jobs', icon: Play },
  { to: '/results', label: 'Results', icon: BarChart2 },
  { to: '/review', label: 'Review Queue', icon: ListChecks },
  { to: '/corrections', label: 'Corrections', icon: CheckSquare },
  { to: '/benchmark', label: 'Benchmark', icon: TrendingUp },
]

export const Sidebar = ({ collapsed, onToggle }) => {
  return (
    <aside
      className={[
        'flex flex-col h-full bg-white border-r border-gray-200 transition-all duration-200',
        collapsed ? 'w-16' : 'w-56',
      ].join(' ')}
      aria-label="Main navigation"
    >
      {/* Logo */}
      <div className={['flex items-center h-16 px-4 border-b border-gray-200 flex-shrink-0', collapsed ? 'justify-center' : 'justify-between'].join(' ')}>
        {!collapsed && (
          <div className="flex items-center gap-2 min-w-0">
            <div className="w-7 h-7 bg-primary-600 rounded-md flex items-center justify-center flex-shrink-0">
              <Scan className="w-4 h-4 text-white" aria-hidden="true" />
            </div>
            <span className="font-bold text-gray-900 truncate">LabelLens</span>
          </div>
        )}
        {collapsed && (
          <div className="w-7 h-7 bg-primary-600 rounded-md flex items-center justify-center">
            <Scan className="w-4 h-4 text-white" aria-hidden="true" />
          </div>
        )}
        <button
          onClick={onToggle}
          className={['p-1 rounded text-gray-400 hover:text-gray-600 hover:bg-gray-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500', collapsed ? 'hidden' : ''].join(' ')}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
        </button>
      </div>

      {/* Nav */}
      <nav className="flex-1 overflow-y-auto py-3 px-2" aria-label="Sidebar navigation">
        <ul className="space-y-0.5" role="list">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <li key={to} role="listitem">
              <NavLink
                to={to}
                end={end}
                className={({ isActive }) =>
                  [
                    'flex items-center rounded-md px-2.5 py-2 text-sm font-medium transition-colors duration-100 gap-2.5',
                    'focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500',
                    isActive
                      ? 'bg-primary-50 text-primary-700'
                      : 'text-gray-600 hover:bg-gray-100 hover:text-gray-900',
                    collapsed ? 'justify-center' : '',
                  ].join(' ')
                }
                title={collapsed ? label : undefined}
              >
                <Icon className="w-4 h-4 flex-shrink-0" aria-hidden="true" />
                {!collapsed && <span className="truncate">{label}</span>}
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>

      {/* Expand button when collapsed */}
      {collapsed && (
        <div className="p-2 border-t border-gray-200">
          <button
            onClick={onToggle}
            className="w-full flex justify-center p-2 rounded text-gray-400 hover:text-gray-600 hover:bg-gray-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
            aria-label="Expand sidebar"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      )}
    </aside>
  )
}

export default Sidebar
