import React, { useState, useEffect } from 'react';
import { Trash2, Search, RefreshCw } from 'lucide-react';
import { fetchHistory, deleteHistoryRecord } from '../services/api';

export default function HistoryPanel({ onSelectRecord }) {
  const [records, setRecords] = useState([]);
  const [loading, setLoading] = useState(true);
  const [filterClass, setFilterClass] = useState('');
  const [searchQuery, setSearchQuery] = useState('');

  const loadRecords = async () => {
    setLoading(true);
    try {
      const data = await fetchHistory(50, 0, filterClass);
      setRecords(data);
    } catch (err) {
      console.error('Failed to load history:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadRecords();
  }, [filterClass]);

  const handleDelete = async (e, id) => {
    e.stopPropagation();
    if (!window.confirm('Delete this scan record?')) return;
    try {
      await deleteHistoryRecord(id);
      setRecords((prev) => prev.filter((r) => r.id !== id));
    } catch {
      alert('Delete failed');
    }
  };

  const filtered = records.filter((r) =>
    r.original_filename?.toLowerCase().includes(searchQuery.toLowerCase())
  );

  return (
    <div className="bg-white rounded-lg border border-[#d0d7de] p-5 flex flex-col gap-4 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-[#1f2328]">Prediction History</h2>
          <p className="text-xs text-[#656d76] mt-0.5">
            Stored scan results in Neon PostgreSQL with Cloudinary image links
          </p>
        </div>
        <button
          onClick={loadRecords}
          disabled={loading}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#f6f8fa] border border-[#d0d7de] text-xs font-medium text-[#1f2328] hover:bg-[#eaeef2] transition-colors"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Refresh</span>
        </button>
      </div>

      {/* Search & Filter */}
      <div className="flex flex-wrap items-center gap-2.5">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="w-3.5 h-3.5 text-[#656d76] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            placeholder="Filter by filename..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full bg-white border border-[#d0d7de] rounded-md pl-8 pr-3 py-1.5 text-xs text-[#1f2328] placeholder-[#656d76] focus:outline-none focus:border-[#0969da]"
          />
        </div>

        <select
          value={filterClass}
          onChange={(e) => setFilterClass(e.target.value)}
          className="bg-white border border-[#d0d7de] rounded-md px-3 py-1.5 text-xs text-[#1f2328] focus:outline-none focus:border-[#0969da]"
        >
          <option value="">All classes</option>
          <option value="epidural">Epidural (EDH)</option>
          <option value="intraparenchymal">Intraparenchymal (IPH)</option>
          <option value="intraventricular">Intraventricular (IVH)</option>
          <option value="normal">Normal</option>
          <option value="subarachnoid">Subarachnoid (SAH)</option>
          <option value="subdural">Subdural (SDH)</option>
        </select>
      </div>

      {/* Clean Data Table */}
      <div className="overflow-x-auto rounded-md border border-[#d0d7de]">
        <table className="w-full text-left text-xs">
          <thead className="bg-[#f6f8fa] text-[#57606a] border-b border-[#d0d7de]">
            <tr>
              <th className="py-2.5 px-3 font-semibold">ID</th>
              <th className="py-2.5 px-3 font-semibold">Filename</th>
              <th className="py-2.5 px-3 font-semibold">Prediction</th>
              <th className="py-2.5 px-3 font-semibold">Confidence</th>
              <th className="py-2.5 px-3 font-semibold">Latency</th>
              <th className="py-2.5 px-3 font-semibold">Timestamp</th>
              <th className="py-2.5 px-3 text-right font-semibold">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#e5e7eb] bg-white">
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={7} className="py-8 text-center text-[#656d76]">
                  {loading ? 'Loading records...' : 'No scan records found.'}
                </td>
              </tr>
            ) : (
              filtered.map((item) => {
                const isNorm = item.predicted_class?.toLowerCase() === 'normal';
                return (
                  <tr
                    key={item.id}
                    onClick={() => onSelectRecord?.(item)}
                    className="hover:bg-[#f6f8fa] cursor-pointer transition-colors"
                  >
                    <td className="py-2.5 px-3 font-mono text-[#0969da]">#{item.id}</td>
                    <td className="py-2.5 px-3 font-medium text-[#1f2328] truncate max-w-[180px]">
                      {item.original_filename}
                    </td>
                    <td className="py-2.5 px-3">
                      <span
                        className={`inline-block px-2 py-0.5 rounded-full text-[11px] font-medium capitalize ${
                          isNorm ? 'bg-[#dafbe1] text-[#1a7f37]' : 'bg-[#ffebe9] text-[#cf222e]'
                        }`}
                      >
                        {item.predicted_class}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 font-mono tabular-nums text-[#1f2328]">
                      {(item.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 font-mono tabular-nums text-[#656d76]">
                      {item.execution_time_ms} ms
                    </td>
                    <td className="py-2.5 px-3 text-[#656d76] whitespace-nowrap">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="py-2.5 px-3 text-right">
                      <button
                        onClick={(e) => handleDelete(e, item.id)}
                        className="p-1 rounded text-[#656d76] hover:text-[#cf222e] hover:bg-[#ffebe9] transition-colors"
                        title="Delete record"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
