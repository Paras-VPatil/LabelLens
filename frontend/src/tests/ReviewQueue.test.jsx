import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import ReviewQueue from '../pages/ReviewQueue'
import * as jobsHook from '../hooks/useJobs'
import * as reviewHook from '../hooks/useReviewQueue'

vi.mock('../hooks/useJobs')
vi.mock('../hooks/useReviewQueue')

const renderQueue = (path = '/review') =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/review" element={<ReviewQueue />} />
        <Route path="/review/:jobId" element={<ReviewQueue />} />
      </Routes>
    </MemoryRouter>
  )

describe('ReviewQueue', () => {
  it('shows job picker when no jobId', () => {
    vi.mocked(jobsHook.useJobs).mockReturnValue({ jobs: [], loading: false, error: null, refetch: vi.fn() })
    vi.mocked(reviewHook.useReviewQueue).mockReturnValue({ records: [], total: 0, totalPages: 1, loading: false, error: null, page: 1, setPage: vi.fn(), refetch: vi.fn() })
    renderQueue('/review')
    expect(screen.getByText(/No completed analyses/i)).toBeInTheDocument()
  })

  it('shows review table when jobId provided', () => {
    vi.mocked(jobsHook.useJobs).mockReturnValue({ jobs: [], loading: false, error: null, refetch: vi.fn() })
    vi.mocked(reviewHook.useReviewQueue).mockReturnValue({
      records: [{
        id: 'rec-00001', current_label: '<=50K', predicted_label: '>50K',
        confidence: 0.87, priority_level: 'high', priority_score: 0.92,
        status: 'pending', signals: [{ id: 'signal_a', name: 'Model Uncertainty', value: 0.9, flagged: true }],
        feature_preview: {}
      }],
      total: 1, totalPages: 1, loading: false, error: null, page: 1, setPage: vi.fn(), refetch: vi.fn()
    })
    renderQueue('/review/job-001')
    expect(screen.getByText('rec-00001')).toBeInTheDocument()
  })
})
