import { describe, it, expect, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import UploadDataset from '../pages/UploadDataset'

vi.mock('../services', () => ({
  datasetService: {
    upload: vi.fn().mockResolvedValue({ id: 'ds-1', num_rows: 100, num_features: 5, target_column: 'target' }),
    validate: vi.fn().mockResolvedValue({ valid: true }),
  },
  jobService: {
    create: vi.fn().mockResolvedValue({ id: 'job-1' }),
  },
}))

const renderUpload = () =>
  render(<MemoryRouter><UploadDataset /></MemoryRouter>)

describe('UploadDataset', () => {
  it('renders the upload zone', () => {
    renderUpload()
    expect(screen.getByText(/Drag and drop your dataset here/i)).toBeInTheDocument()
  })

  it('shows supported formats', () => {
    renderUpload()
    expect(screen.getByText(/CSV, Parquet, JSON/i)).toBeInTheDocument()
  })

  it('shows the Start Analysis description text', () => {
    renderUpload()
    // Verify the instructional flow text is present
    expect(screen.getByText(/What happens after upload/i)).toBeInTheDocument()
  })

  it('shows error for unsupported file type via drop', () => {
    renderUpload()
    const zone = screen.getByRole('button', { name: /Upload file/i })

    // Build a minimal DragEvent with dataTransfer.files containing a .txt file
    const file = new File(['content'], 'test.txt', { type: 'text/plain' })
    const dataTransfer = { files: [file] }

    fireEvent.dragOver(zone, { dataTransfer })
    fireEvent.drop(zone, { dataTransfer })

    expect(screen.getByText(/Unsupported file type/i)).toBeInTheDocument()
  })
})
