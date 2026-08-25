const delay = (ms = 400) => new Promise((r) => setTimeout(r, ms))

const generateRecord = (id, overrides = {}) => ({
  id: `rec-${String(id).padStart(5, '0')}`,
  record_index: id,
  current_label: 'Class A',
  predicted_label: 'Class B',
  confidence: parseFloat((Math.random() * 0.6 + 0.4).toFixed(3)),
  priority_score: parseFloat((Math.random()).toFixed(3)),
  priority_level: ['high', 'medium', 'low'][Math.floor(Math.random() * 3)],
  status: 'pending',
  signals: [
    { id: 'signal_a', name: 'Model Uncertainty', value: parseFloat((Math.random()).toFixed(3)), flagged: Math.random() > 0.4 },
    { id: 'signal_b', name: 'Neighborhood Disagreement', value: parseFloat((Math.random()).toFixed(3)), flagged: Math.random() > 0.5 },
    { id: 'signal_c', name: 'Ensemble Disagreement', value: parseFloat((Math.random()).toFixed(3)), flagged: Math.random() > 0.5 },
    { id: 'signal_d', name: 'Feature Outlierness', value: parseFloat((Math.random()).toFixed(3)), flagged: Math.random() > 0.6 },
  ],
  feature_preview: {
    'age': 38 + id % 30,
    'education': ['Bachelors', 'Masters', 'HS-grad', 'Some-college'][id % 4],
    'hours_per_week': 40 + (id % 20),
    'occupation': ['Tech-support', 'Craft-repair', 'Sales', 'Exec-managerial'][id % 4],
  },
  ...overrides,
})

const HIGH_RECORDS = Array.from({ length: 40 }, (_, i) =>
  generateRecord(i + 1, {
    priority_level: 'high',
    priority_score: parseFloat((0.7 + Math.random() * 0.3).toFixed(3)),
    current_label: i % 2 === 0 ? '<=50K' : '>50K',
    predicted_label: i % 2 === 0 ? '>50K' : '<=50K',
  })
)
const MED_RECORDS = Array.from({ length: 60 }, (_, i) =>
  generateRecord(i + 41, {
    priority_level: 'medium',
    priority_score: parseFloat((0.4 + Math.random() * 0.3).toFixed(3)),
    current_label: i % 2 === 0 ? '<=50K' : '>50K',
    predicted_label: i % 2 === 0 ? '>50K' : '<=50K',
  })
)
const LOW_RECORDS = Array.from({ length: 50 }, (_, i) =>
  generateRecord(i + 101, {
    priority_level: 'low',
    priority_score: parseFloat((Math.random() * 0.4).toFixed(3)),
    current_label: i % 2 === 0 ? '<=50K' : '>50K',
    predicted_label: i % 2 === 0 ? '>50K' : '<=50K',
  })
)

export const ALL_RECORDS = [...HIGH_RECORDS, ...MED_RECORDS, ...LOW_RECORDS]

export const getReviewQueue = async (jobId, { page = 1, pageSize = 20, priority, status, search } = {}) => {
  await delay()
  let filtered = [...ALL_RECORDS]
  if (priority) filtered = filtered.filter((r) => r.priority_level === priority)
  if (status) filtered = filtered.filter((r) => r.status === status)
  if (search) filtered = filtered.filter((r) => r.id.includes(search) || r.current_label.toLowerCase().includes(search.toLowerCase()))
  const total = filtered.length
  const start = (page - 1) * pageSize
  return { records: filtered.slice(start, start + pageSize), total, page, pageSize, totalPages: Math.ceil(total / pageSize) }
}

export const getRecord = async (jobId, recordId) => {
  await delay()
  return ALL_RECORDS.find((r) => r.id === recordId) || null
}

export const applyCorrection = async (jobId, recordId, payload) => {
  await delay(600)
  const rec = ALL_RECORDS.find((r) => r.id === recordId)
  if (rec) { rec.status = 'corrected'; rec.corrected_label = payload.new_label }
  return { success: true, record_id: recordId, new_label: payload.new_label }
}

export const skipRecord = async (jobId, recordId) => {
  await delay(300)
  const rec = ALL_RECORDS.find((r) => r.id === recordId)
  if (rec) rec.status = 'skipped'
  return { success: true }
}

export const keepRecord = async (jobId, recordId) => {
  await delay(300)
  const rec = ALL_RECORDS.find((r) => r.id === recordId)
  if (rec) rec.status = 'kept'
  return { success: true }
}
