import React from 'react'
import { Routes, Route } from 'react-router-dom'
import { AppLayout } from './components/layout'
import Dashboard from './pages/Dashboard'
import UploadDataset from './pages/UploadDataset'
import AnalysisJobProgress from './pages/AnalysisJobProgress'
import ResultsDashboard from './pages/ResultsDashboard'
import ReviewQueue from './pages/ReviewQueue'
import Corrections from './pages/Corrections'
import Benchmark from './pages/Benchmark'

export default function App() {
  return (
    <AppLayout>
      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/upload" element={<UploadDataset />} />
        <Route path="/jobs" element={<AnalysisJobProgress />} />
        <Route path="/jobs/:jobId" element={<AnalysisJobProgress />} />
        <Route path="/results" element={<ResultsDashboard />} />
        <Route path="/results/:jobId" element={<ResultsDashboard />} />
        <Route path="/review" element={<ReviewQueue />} />
        <Route path="/review/:jobId" element={<ReviewQueue />} />
        <Route path="/corrections" element={<Corrections />} />
        <Route path="/benchmark" element={<Benchmark />} />
      </Routes>
    </AppLayout>
  )
}
