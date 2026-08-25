import React, { useState } from 'react'
import { useLocation } from 'react-router-dom'
import Sidebar from './Sidebar'
import Header from './Header'

const PAGE_TITLES = {
  '/': { title: 'Dashboard', subtitle: null },
  '/upload': { title: 'Upload Dataset', subtitle: 'Start a new analysis' },
  '/jobs': { title: 'Analysis Jobs', subtitle: 'Track your pipeline runs' },
  '/results': { title: 'Results', subtitle: null },
  '/review': { title: 'Review Queue', subtitle: null },
  '/corrections': { title: 'Corrections', subtitle: null },
  '/benchmark': { title: 'Benchmark', subtitle: 'Impact of corrections' },
}

export const AppLayout = ({ children }) => {
  const [collapsed, setCollapsed] = useState(false)
  const location = useLocation()

  const pathKey = Object.keys(PAGE_TITLES).find(
    (k) => k === location.pathname || (k !== '/' && location.pathname.startsWith(k))
  )
  const { title, subtitle } = PAGE_TITLES[pathKey] || { title: 'LabelLens', subtitle: null }

  return (
    <div className="flex h-screen bg-gray-50 overflow-hidden">
      {/* Sidebar */}
      <div className="hidden md:flex flex-shrink-0">
        <Sidebar collapsed={collapsed} onToggle={() => setCollapsed((c) => !c)} />
      </div>

      {/* Main content */}
      <div className="flex flex-col flex-1 min-w-0 overflow-hidden">
        <Header title={title} subtitle={subtitle} />
        <main className="flex-1 overflow-y-auto p-6" id="main-content" tabIndex={-1}>
          {children}
        </main>
      </div>
    </div>
  )
}

export default AppLayout
