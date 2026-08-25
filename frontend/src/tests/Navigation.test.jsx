import { describe, it, expect } from 'vitest'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { AppLayout } from '../components/layout'

const renderLayout = (path = '/') =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <AppLayout>
        <p>Content</p>
      </AppLayout>
    </MemoryRouter>
  )

describe('Navigation', () => {
  it('renders the sidebar navigation', () => {
    renderLayout()
    // The inner <nav> has aria-label="Sidebar navigation"
    expect(screen.getByRole('navigation', { name: /Sidebar navigation/i })).toBeInTheDocument()
  })

  it('shows all nav links', () => {
    renderLayout()
    // "Dashboard" appears in both the sidebar link and the header h1.
    // Scope the query to the sidebar nav to avoid ambiguity.
    const nav = screen.getByRole('navigation', { name: /Sidebar navigation/i })
    expect(within(nav).getByText('Dashboard')).toBeInTheDocument()
    expect(within(nav).getByText('Upload Dataset')).toBeInTheDocument()
    expect(within(nav).getByText('Review Queue')).toBeInTheDocument()
    expect(within(nav).getByText('Corrections')).toBeInTheDocument()
    expect(within(nav).getByText('Benchmark')).toBeInTheDocument()
  })

  it('renders main content', () => {
    renderLayout()
    expect(screen.getByText('Content')).toBeInTheDocument()
  })
})
