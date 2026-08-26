const delay = (ms = 600) => new Promise((r) => setTimeout(r, ms))

export const MOCK_DATASETS = [
  {
    id: 'ds-001',
    name: 'Adult Income Census',
    filename: 'adult.csv',
    size_bytes: 3974305,
    num_rows: 32561,
    num_features: 14,
    target_column: 'income',
    classes: ['<=50K', '>50K'],
    uploaded_at: '2026-08-20T10:30:00Z',
    status: 'ready',
  },
  {
    id: 'ds-002',
    name: 'Breast Cancer Wisconsin',
    filename: 'wdbc.csv',
    size_bytes: 124538,
    num_rows: 569,
    num_features: 30,
    target_column: 'diagnosis',
    classes: ['Malignant', 'Benign'],
    uploaded_at: '2026-08-22T14:15:00Z',
    status: 'ready',
  },
  {
    id: 'ds-003',
    name: 'Wine Quality',
    filename: 'wine.csv',
    size_bytes: 84236,
    num_rows: 1599,
    num_features: 11,
    target_column: 'quality',
    classes: ['Low', 'Medium', 'High'],
    uploaded_at: '2026-08-24T09:00:00Z',
    status: 'ready',
  },
]

export const uploadDataset = async (file, onProgress) => {
  await delay(800)
  for (let p = 0; p <= 100; p += 20) {
    await delay(150)
    onProgress?.(p)
  }
  const newDs = {
    id: `ds-${Date.now()}`,
    name: file.name.replace(/\.[^.]+$/, ''),
    filename: file.name,
    size_bytes: file.size,
    num_rows: Math.floor(Math.random() * 5000) + 500,
    num_features: Math.floor(Math.random() * 20) + 5,
    target_column: 'target',
    classes: ['Class A', 'Class B'],
    uploaded_at: new Date().toISOString(),
    status: 'ready',
  }
  MOCK_DATASETS.unshift(newDs)
  return newDs
}

export const listDatasets = async () => { await delay(); return MOCK_DATASETS }
export const getDataset = async (id) => { await delay(); return MOCK_DATASETS.find((d) => d.id === id) || null }
export const deleteDataset = async () => { await delay(); return { success: true } }
export const validateDataset = async (id) => { await delay(1000); return { valid: true, dataset_id: id, issues: [] } }
