import type {
  DashboardSummaryResponse,
  HealthResponse,
  DatasetSummary,
  DatasetListResponse,
  DatasetDetailResponse,
  DatasetPreviewResponse,
  PreprocessingRequest,
  PreprocessingResult,
  RuntimeInfoResponse,
  TrainingStartRequest,
  TrainingJobResponse,
  ModelResponse,
  GenerateCohortRequest,
  GeneratedCohortResponse,
  GeneratedCohortPreviewResponse,
  EvaluationResponse,
  ReportResponse,
} from '../types/api';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export class ApiClient {
  private baseUrl: string;

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl.replace(/\/+$/, '');
  }

  getBaseUrl(): string {
    return this.baseUrl;
  }

  async getHealth(): Promise<{ data: HealthResponse | null; latencyMs: number; error: string | null }> {
    const startTime = performance.now();
    try {
      const response = await fetch(`${this.baseUrl}/api/health`, {
        method: 'GET',
        headers: {
          'Accept': 'application/json',
        },
      });

      const latencyMs = Math.round(performance.now() - startTime);

      if (!response.ok) {
        return {
          data: null,
          latencyMs,
          error: `HTTP ${response.status}: ${response.statusText}`,
        };
      }

      const data: HealthResponse = await response.json();
      return { data, latencyMs, error: null };
    } catch (err: unknown) {
      const latencyMs = Math.round(performance.now() - startTime);
      const message = err instanceof Error ? err.message : 'Failed to connect to backend server';
      return { data: null, latencyMs, error: message };
    }
  }

  async getDashboardSummary(): Promise<{ data: DashboardSummaryResponse | null; error: string | null }> {
    try {
      const response = await fetch(`${this.baseUrl}/api/dashboard/summary`, {
        method: 'GET',
        headers: {
          'Accept': 'application/json',
        },
      });

      if (!response.ok) {
        return {
          data: null,
          error: `HTTP ${response.status}: ${response.statusText}`,
        };
      }

      const data: DashboardSummaryResponse = await response.json();
      return { data, error: null };
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Failed to retrieve dashboard summary';
      return { data: null, error: message };
    }
  }

  async uploadDataset(
    file: File,
    name?: string
  ): Promise<{ data: DatasetSummary | null; error: string | null }> {
    try {
      const formData = new FormData();
      formData.append('file', file);
      if (name && name.trim()) {
        formData.append('name', name.trim());
      }

      const response = await fetch(`${this.baseUrl}/api/datasets/upload`, {
        method: 'POST',
        body: formData,
      });

      const json = await response.json();

      if (!response.ok) {
        return {
          data: null,
          error: json.message || json.detail || `Upload failed with HTTP ${response.status}`,
        };
      }

      return { data: json as DatasetSummary, error: null };
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Network error during dataset upload';
      return { data: null, error: message };
    }
  }

  async listDatasets(
    page: number = 1,
    pageSize: number = 10
  ): Promise<{ data: DatasetListResponse | null; error: string | null }> {
    try {
      const response = await fetch(
        `${this.baseUrl}/api/datasets?page=${page}&page_size=${pageSize}`,
        {
          method: 'GET',
          headers: { 'Accept': 'application/json' },
        }
      );

      if (!response.ok) {
        const json = await response.json().catch(() => ({}));
        return {
          data: null,
          error: json.message || json.detail || `HTTP ${response.status}: Failed to list datasets`,
        };
      }

      const data: DatasetListResponse = await response.json();
      return { data, error: null };
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Failed to retrieve datasets';
      return { data: null, error: message };
    }
  }

  async getDatasetDetail(
    datasetId: string
  ): Promise<{ data: DatasetDetailResponse | null; error: string | null }> {
    try {
      const response = await fetch(`${this.baseUrl}/api/datasets/${encodeURIComponent(datasetId)}`, {
        method: 'GET',
        headers: { 'Accept': 'application/json' },
      });

      const json = await response.json();

      if (!response.ok) {
        return {
          data: null,
          error: json.message || json.detail || `HTTP ${response.status}: Failed to get dataset detail`,
        };
      }

      return { data: json as DatasetDetailResponse, error: null };
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Failed to retrieve dataset profile';
      return { data: null, error: message };
    }
  }

  async getDatasetPreview(
    datasetId: string,
    offset: number = 0,
    limit: number = 20
  ): Promise<{ data: DatasetPreviewResponse | null; error: string | null }> {
    try {
      const response = await fetch(
        `${this.baseUrl}/api/datasets/${encodeURIComponent(datasetId)}/preview?offset=${offset}&limit=${limit}`,
        {
          method: 'GET',
          headers: { 'Accept': 'application/json' },
        }
      );

      const json = await response.json();

      if (!response.ok) {
        return {
          data: null,
          error: json.message || json.detail || `HTTP ${response.status}: Failed to preview dataset`,
        };
      }

      return { data: json as DatasetPreviewResponse, error: null };
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Failed to preview dataset rows';
      return { data: null, error: message };
    }
  }

  async deleteDataset(
    datasetId: string
  ): Promise<{ success: boolean; error: string | null }> {
    try {
      const response = await fetch(`${this.baseUrl}/api/datasets/${encodeURIComponent(datasetId)}`, {
        method: 'DELETE',
        headers: { 'Accept': 'application/json' },
      });

      if (!response.ok) {
        const json = await response.json().catch(() => ({}));
        return {
          success: false,
          error: json.message || json.detail || `HTTP ${response.status}: Failed to delete dataset`,
        };
      }

      return { success: true, error: null };
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Failed to delete dataset';
      return { success: false, error: message };
    }
  }

  async preprocessDataset(
    datasetId: string,
    request: PreprocessingRequest
  ): Promise<{ data: PreprocessingResult | null; error: string | null }> {
    try {
      const response = await fetch(
        `${this.baseUrl}/api/datasets/${encodeURIComponent(datasetId)}/preprocess`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Accept': 'application/json',
          },
          body: JSON.stringify(request),
        }
      );

      const json = await response.json();

      if (!response.ok) {
        return {
          data: null,
          error: json.message || json.detail || `HTTP ${response.status}: Preprocessing failed`,
        };
      }

      return { data: json as PreprocessingResult, error: null };
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Network error during preprocessing';
      return { data: null, error: message };
    }
  }

  private async requestJson<T>(
    path: string,
    init?: RequestInit
  ): Promise<{ data: T | null; error: string | null }> {
    try {
      const response = await fetch(`${this.baseUrl}${path}`, {
        headers: {
          Accept: 'application/json',
          ...(init?.body && !(init.body instanceof FormData)
            ? { 'Content-Type': 'application/json' }
            : {}),
          ...init?.headers,
        },
        ...init,
      });
      const json = await response.json().catch(() => ({}));
      if (!response.ok) {
        return {
          data: null,
          error: json.message || json.detail || `HTTP ${response.status}: Request failed`,
        };
      }
      return { data: json as T, error: null };
    } catch (err: unknown) {
      return {
        data: null,
        error: err instanceof Error ? err.message : 'Network error',
      };
    }
  }

  async seedSampleDataset(
    modality: 'tabular' | 'breast_cancer' | 'imaging' = 'tabular'
  ): Promise<{ data: DatasetSummary | null; error: string | null }> {
    return this.requestJson<DatasetSummary>(
      `/api/datasets/seed-sample?modality=${modality}`,
      { method: 'POST' }
    );
  }

  async uploadImagingDataset(
    file: File,
    name?: string
  ): Promise<{ data: DatasetSummary | null; error: string | null }> {
    const formData = new FormData();
    formData.append('file', file);
    if (name && name.trim()) formData.append('name', name.trim());
    return this.requestJson<DatasetSummary>('/api/datasets/upload-imaging', {
      method: 'POST',
      body: formData,
    });
  }

  async getRuntimeInfo() {
    return this.requestJson<RuntimeInfoResponse>('/api/training/runtime');
  }

  async startTraining(request: TrainingStartRequest) {
    return this.requestJson<TrainingJobResponse>('/api/training/start', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  async listTrainingJobs() {
    return this.requestJson<TrainingJobResponse[]>('/api/training/jobs');
  }

  async getTrainingJob(jobId: string) {
    return this.requestJson<TrainingJobResponse>(
      `/api/training/jobs/${encodeURIComponent(jobId)}`
    );
  }

  async stopTrainingJob(jobId: string) {
    return this.requestJson<TrainingJobResponse>(
      `/api/training/jobs/${encodeURIComponent(jobId)}/stop`,
      { method: 'POST' }
    );
  }

  async listModels() {
    return this.requestJson<ModelResponse[]>('/api/models');
  }

  async generateCohort(request: GenerateCohortRequest) {
    return this.requestJson<GeneratedCohortResponse>('/api/generate', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  }

  async listGeneratedCohorts() {
    return this.requestJson<GeneratedCohortResponse[]>('/api/generated');
  }

  async previewGeneratedCohort(cohortId: string, limit = 25) {
    return this.requestJson<GeneratedCohortPreviewResponse>(
      `/api/generated/${encodeURIComponent(cohortId)}/preview?limit=${limit}`
    );
  }

  async deleteGeneratedCohort(cohortId: string) {
    return this.requestJson<{ deleted: boolean; cohort_id: string }>(
      `/api/generated/${encodeURIComponent(cohortId)}`,
      { method: 'DELETE' }
    );
  }

  getCohortDownloadUrl(cohortId: string): string {
    return `${this.baseUrl}/api/generated/${encodeURIComponent(cohortId)}/download`;
  }

  async runEvaluation(cohortId: string, targetColumn?: string) {
    return this.requestJson<EvaluationResponse>('/api/evaluations/run', {
      method: 'POST',
      body: JSON.stringify({
        cohort_id: cohortId,
        target_column: targetColumn || null,
      }),
    });
  }

  async listEvaluations() {
    return this.requestJson<EvaluationResponse[]>('/api/evaluations');
  }

  async generateReport(evaluationId: string, title?: string) {
    return this.requestJson<ReportResponse>('/api/reports/generate', {
      method: 'POST',
      body: JSON.stringify({
        evaluation_id: evaluationId,
        title: title || null,
      }),
    });
  }

  async listReports() {
    return this.requestJson<ReportResponse[]>('/api/reports');
  }

  getReportDownloadUrl(reportId: string): string {
    return `${this.baseUrl}/api/reports/${encodeURIComponent(reportId)}/download`;
  }

  async getEpsilonSweep() {
    return this.requestJson<import('../types/api').EpsilonSweepResponse>(
      '/api/experiments/epsilon-sweep'
    );
  }

  async getTabularBaselines() {
    return this.requestJson<{ available: boolean; rows: Record<string, string>[] }>(
      '/api/experiments/tabular-baselines'
    );
  }

  async getImagingMultiseed() {
    return this.requestJson<{
      available: boolean;
      rows: Record<string, string>[];
      summary?: Record<string, any> | null;
    }>('/api/experiments/imaging-multiseed');
  }

  async getBlindTestSample(cohortId?: string, count: number = 12) {
    const q = new URLSearchParams();
    q.set('count', String(count));
    if (cohortId) q.set('cohort_id', cohortId);
    return this.requestJson<import('../types/api').BlindTestSampleResponse>(
      `/api/blind-test/sample?${q.toString()}`
    );
  }

  async submitBlindTest(sessionId: string, answers: { item_id: string; guess: string }[]) {
    return this.requestJson<import('../types/api').BlindTestSubmitResponse>('/api/blind-test/submit', {
      method: 'POST',
      body: JSON.stringify({ session_id: sessionId, answers }),
    });
  }
}

export const api = new ApiClient();
