import React, { useCallback, useEffect, useState } from 'react';
import {
  FolderArchive,
  Download,
  Eye,
  Trash2,
  RefreshCw,
} from 'lucide-react';
import { api } from '../services/api';
import type {
  GeneratedCohortPreviewResponse,
  GeneratedCohortResponse,
} from '../types/api';
import { EmptyState } from '../components/EmptyState';

export const GeneratedDatasetsPage: React.FC = () => {
  const [cohorts, setCohorts] = useState<GeneratedCohortResponse[]>([]);
  const [preview, setPreview] = useState<GeneratedCohortPreviewResponse | null>(null);
  const [selectedCohort, setSelectedCohort] = useState<GeneratedCohortResponse | null>(null);

  const loadCohorts = useCallback(async () => {
    const res = await api.listGeneratedCohorts();
    if (res.data) setCohorts(res.data);
  }, []);

  useEffect(() => {
    loadCohorts();
  }, [loadCohorts]);

  const handlePreview = async (cohort: GeneratedCohortResponse) => {
    setSelectedCohort(cohort);
    const res = await api.previewGeneratedCohort(cohort.id, 20);
    if (res.data) setPreview(res.data);
  };

  const handleDelete = async (cohortId: string) => {
    await api.deleteGeneratedCohort(cohortId);
    if (selectedCohort?.id === cohortId) {
      setSelectedCohort(null);
      setPreview(null);
    }
    await loadCohorts();
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-2">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-lg bg-teal-50 border border-teal-200 text-teal-700 flex items-center justify-center">
              <FolderArchive className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-bold text-slate-900">Generated Datasets Library</h2>
                <span className="text-[11px] font-semibold uppercase px-2 py-0.5 rounded-full bg-teal-50 text-teal-700 border border-teal-200">
                  Export & Augmentation
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Inspect and export synthetic tabular EHR cohorts (CSV) and chest radiograph archives (ZIP)
              </p>
            </div>
          </div>
          <button
            onClick={loadCohorts}
            className="px-3 py-1.5 text-xs font-medium text-slate-600 bg-slate-50 hover:bg-slate-100 rounded-lg border border-slate-200 flex items-center gap-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Refresh
          </button>
        </div>
      </div>

      {/* Cohorts Repository List */}
      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-bold text-slate-900">Synthetic Cohorts in Repository</h3>
          <span className="text-xs text-slate-500 font-mono">{cohorts.length} cohorts stored</span>
        </div>

        {cohorts.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <tr>
                  <th className="px-3 py-2 font-semibold">Cohort Name</th>
                  <th className="px-3 py-2 font-semibold">Modality</th>
                  <th className="px-3 py-2 font-semibold">Samples</th>
                  <th className="px-3 py-2 font-semibold">Size</th>
                  <th className="px-3 py-2 font-semibold text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {cohorts.map((c) => (
                  <tr key={c.id} className="hover:bg-slate-50">
                    <td className="px-3 py-2.5">
                      <div className="font-semibold text-slate-800">{c.name}</div>
                      <div className="text-[10px] font-mono text-slate-400">{c.id}</div>
                    </td>
                    <td className="px-3 py-2.5">
                      <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-700 text-[11px] font-medium">
                        {c.modality}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-mono">{c.sample_count.toLocaleString()}</td>
                    <td className="px-3 py-2.5 font-mono">
                      {(c.file_size_bytes / 1024).toFixed(1)} KB
                    </td>
                    <td className="px-3 py-2.5 text-right space-x-2">
                      <button
                        onClick={() => handlePreview(c)}
                        className="px-2.5 py-1 rounded bg-slate-100 hover:bg-slate-200 text-slate-700 text-[11px] font-medium inline-flex items-center gap-1"
                      >
                        <Eye className="w-3 h-3" /> Preview
                      </button>
                      <a
                        href={api.getCohortDownloadUrl(c.id)}
                        className="px-2.5 py-1 rounded bg-teal-50 hover:bg-teal-100 text-teal-800 border border-teal-200 text-[11px] font-semibold inline-flex items-center gap-1"
                      >
                        <Download className="w-3 h-3" /> Download
                      </a>
                      <button
                        onClick={() => handleDelete(c.id)}
                        className="p-1 text-slate-400 hover:text-rose-600"
                        title="Delete cohort"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            icon={FolderArchive}
            badge="Repository Empty"
            title="No Synthetic Datasets Generated Yet"
            description="Generate a synthetic cohort in Synthetic Generation. Exportable CSV tables and X-ray ZIP archives stored in `backend/storage/generated/` will appear here."
          />
        )}
      </div>

      {/* Preview Panel */}
      {selectedCohort && preview && (
        <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-xs space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-900">
              Preview: {selectedCohort.name}
            </h3>
            <span className="text-xs font-mono text-slate-500">
              Showing up to 20 of {preview.total_samples} samples
            </span>
          </div>

          {preview.modality === 'tabular' ? (
            <div className="overflow-x-auto border border-slate-200 rounded-lg">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    {preview.columns.map((col) => (
                      <th key={col} className="px-3 py-2 font-semibold whitespace-nowrap">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                  {preview.rows.map((row, idx) => (
                    <tr key={idx}>
                      {preview.columns.map((col) => (
                        <td key={col} className="px-3 py-1.5 whitespace-nowrap">
                          {String(row[col] ?? '')}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="grid grid-cols-3 sm:grid-cols-6 gap-3">
              {preview.images.map((img) => (
                <div
                  key={img.filename}
                  className="rounded-lg border border-slate-200 p-2 bg-slate-950 text-center"
                >
                  <img
                    src={`${api.getBaseUrl()}${img.url}`}
                    alt={img.label}
                    className="w-full aspect-square object-contain rounded"
                  />
                  <div className="text-[10px] font-semibold text-teal-300 mt-1">{img.label}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
