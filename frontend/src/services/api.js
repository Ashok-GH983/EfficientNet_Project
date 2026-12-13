/**
 * API Service for Intracranial Hemorrhage Detection backend.
 */

const BASE_ORIGIN = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '');
const API_BASE = `${BASE_ORIGIN}/api`;

export async function checkSystemHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error(`Health check failed with status ${res.status}`);
    return await res.json();
  } catch (error) {
    console.error('System health check error:', error);
    return { status: 'offline', model_loaded: false, device: 'unknown' };
  }
}

export async function predictScan(file) {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.detail || `Inference failed with status ${res.status}`);
  }

  return await res.json();
}

export async function fetchHistory(limit = 20, offset = 0, classFilter = '') {
  let url = `${API_BASE}/history?limit=${limit}&offset=${offset}`;
  if (classFilter) url += `&class_filter=${encodeURIComponent(classFilter)}`;

  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch history (Status ${res.status})`);
  return await res.json();
}

export async function deleteHistoryRecord(id) {
  const res = await fetch(`${API_BASE}/history/${id}`, { method: 'DELETE' });
  if (!res.ok) throw new Error(`Failed to delete record ${id}`);
  return true;
}
