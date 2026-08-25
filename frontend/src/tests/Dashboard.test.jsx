import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import Dashboard from '../pages/Dashboard'
import * as jobsHook from '../hooks/useJobs'
import * as resultsHook from '../hooks/useResults'

vi.mock('../hooks/useJobs')
vi.mock('../hooks/useResults')

const renderDashboard = () =>
  render(
    <MemoryRouter>
      <Dashboard />
    </MemoryRouter>
  )

describe('Dashboard', () => {
  it('shows loading state initially', () => {
    vi.mocked(jobsHook.useJobs).mockReturnValue({ jobs: [], loading: true, error: null, refetch: vi.fn() })
    vi.mocked(resultsHook.useResults).mockReturnValue({ results: null, loading: true, error: null, refetch: vi.fn() })
    renderDashboard()
    expect(screen.getByRole('status')).toBeInTheDocument()
  })

  it('shows empty state when no jobs', () => {
    vi.mocked(jobsHook.useJobs).mockReturnValue({ jobs: [], loading: false, error: null, refetch: vi.fn() })
    vi.mocked(resultsHook.useResults).mockReturnValue({ results: null, loading: false, error: null, refetch: vi.fn() })
    renderDashboard()
    expect(screen.getByText(/No analysis yet/i)).toBeInTheDocument()
    expect(screen.getByText(/Upload Dataset/i)).toBeInTheDocument()
  })

  it('shows error state on error', () => {
    vi.mocked(jobsHook.useJobs).mockReturnValue({ jobs: [], loading: false, error: 'Network error', refetch: vi.fn() })
    vi.mocked(resultsHook.useResults).mockReturnValue({ results: null, loading: false, error: null, refetch: vi.fn() })
    renderDashboard()
    expect(screen.getByRole('alert')).toBeInTheDocument()
  })

  it('shows jobs list when jobs exist', () => {
    const mockJob = {
      id: 'job-001', dataset_name: 'Test Dataset', status: 'completed',
      created_at: '2026-08-20T11:00:00Z', completed_at: '2026-08-20T11:08:32Z', result_id: 'res-001'
    }
    vi.mocked(jobsHook.useJobs).mockReturnValue({ jobs: [mockJob], loading: false, error: null, refetch: vi.fn() })
    vi.mocked(resultsHook.useResults).mockReturnValue({ results: null, loading: false, error: null, refetch: vi.fn() })
    renderDashboard()
    // 'Test Dataset' may appear in the header subtitle and job list — use getAllByText
    const matches = screen.getAllByText(/Test Dataset/i)
    expect(matches.length).toBeGreaterThan(0)
  })
})
