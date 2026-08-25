import React from 'react'
import { User, Bell } from 'lucide-react'

export const Header = ({ title, subtitle }) => (
  <header className="h-16 bg-white border-b border-gray-200 flex items-center justify-between px-6 flex-shrink-0">
    <div className="min-w-0">
      <h1 className="text-lg font-semibold text-gray-900 truncate">{title}</h1>
      {subtitle && <p className="text-xs text-gray-500 truncate">{subtitle}</p>}
    </div>
    <div className="flex items-center gap-3 ml-4">
      <button
        className="p-2 rounded-md text-gray-400 hover:text-gray-600 hover:bg-gray-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary-500"
        aria-label="Notifications"
      >
        <Bell className="w-4 h-4" aria-hidden="true" />
      </button>
      <div className="flex items-center gap-2">
        <div className="w-8 h-8 bg-primary-100 rounded-full flex items-center justify-center">
          <User className="w-4 h-4 text-primary-600" aria-hidden="true" />
        </div>
        <span className="text-sm text-gray-700 font-medium hidden sm:block">Analyst</span>
      </div>
    </div>
  </header>
)

export default Header
