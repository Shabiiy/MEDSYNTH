export type ConnectionState = 'connected' | 'connecting' | 'unavailable';

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  environment: string;
  timestamp: string;
}

export interface JobSummary {
  id: string;
  title: string;
  job_type: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  progress: number;
  created_at: string;
  completed_at?: string | null;
}

export interface DashboardSummaryResponse {
  total_datasets: number;
  total_synthetic_samples: number;
  total_models_trained: number;
  active_training_jobs: number;
  storage_used_bytes: number;
  system_status: string;
  recent_jobs: JobSummary[];
  dataset_breakdown: {
    tabular_records: number;
    medical_imaging: number;
  };
  last_updated: string;
}

export interface DatasetColumnInfo {
  name: string;
  inferred_type: 'numeric' | 'categorical' | 'boolean' | 'datetime' | 'text';
  missing_count: number;
  missing_percentage: number;
  unique_count: number;
  sample_values: (string | number | boolean | null)[];
  is_likely_identifier: boolean;
}

export interface DatasetSummary {
  id: string;
  name: string;
  filename: string;
  file_size_bytes: number;
  row_count: number;
  column_count: number;
  status: string;
  modality?: 'tabular' | 'imaging' | string;
  is_derived: boolean;
  parent_dataset_id?: string | null;
  created_at: string;
  updated_at: string;
}

export interface DatasetListResponse {
  items: DatasetSummary[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface DatasetPreviewResponse {
  dataset_id: string;
  columns: string[];
  column_types: Record<string, string>;
  rows: Record<string, any>[];
  total_rows: number;
  offset: number;
  limit: number;
}

export interface NumericStats {
  count: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  q25: number | null;
  median: number | null;
  q75: number | null;
  max: number | null;
}

export interface CategoryFrequency {
  category: string;
  count: number;
  percentage: number;
}

export interface CategoricalStats {
  unique_count: number;
  top_categories: CategoryFrequency[];
}

export interface DataQualityWarning {
  code: string;
  level: 'info' | 'warning' | 'critical';
  column?: string | null;
  message: string;
}

export interface DatasetProfile {
  row_count: number;
  column_count: number;
  duplicate_rows: number;
  duplicate_percentage: number;
  total_missing_cells: number;
  overall_missing_percentage: number;
  columns: DatasetColumnInfo[];
  numeric_stats: Record<string, NumericStats>;
  categorical_stats: Record<string, CategoricalStats>;
  correlation_matrix: Record<string, Record<string, number | null>>;
  warnings: DataQualityWarning[];
  identifier_columns: string[];
  correlation_note: string;
}

export interface DatasetDetailResponse {
  dataset: DatasetSummary;
  columns: DatasetColumnInfo[];
  profile: DatasetProfile;
  preprocessing_config?: Record<string, any> | null;
}

export interface PreprocessingRequest {
  selected_columns?: string[];
  missing_value_strategy:
    | 'none'
    | 'drop_rows'
    | 'mean'
    | 'median'
    | 'impute_median'
    | 'keep_with_indicator'
    | 'mode'
    | 'constant';
  missing_value_constant?: any;
  treat_zero_as_missing?: boolean;
  drop_duplicates: boolean;
  numeric_scaling: 'none' | 'minmax' | 'standard' | 'robust';
  scaling_columns?: string[];
  categorical_encoding: 'none' | 'onehot' | 'label';
  encoding_columns?: string[];
}

export interface PreprocessingResult {
  derived_dataset_id: string;
  parent_dataset_id: string;
  name: string;
  original_rows: number;
  final_rows: number;
  original_columns: number;
  final_columns: number;
  transformations_applied: string[];
  dropped_rows: number;
  dropped_columns: number;
  created_at: string;
  artifact_path: string;
}

export interface RuntimeInfoResponse {
  torch_version: string;
  cuda_available: boolean;
  device: string;
  device_name: string;
  cpu_count: number;
}

export interface TrainingStartRequest {
  dataset_id: string;
  model_name?: string;
  model_type: 'medgan' | 'ctgan' | 'tvae' | 'xray_dcgan';
  target_column?: string;
  epochs: number;
  batch_size: number;
  latent_dim: number;
  learning_rate: number;
  dp_enabled: boolean;
  target_epsilon: number;
  delta: number;
  max_grad_norm: number;
}

export interface EpochLossPoint {
  epoch: number;
  ae_loss: number | null;
  g_loss: number;
  d_loss: number;
  val_loss?: number | null;
  epsilon: number | null;
  grad_norm_d?: number | null;
  grad_norm_g?: number | null;
  noise_multiplier?: number | null;
  clip_norm?: number | null;
  lr?: number | null;
}

export interface TrainingJobResponse {
  id: string;
  title: string;
  model_id: string;
  dataset_id: string;
  model_type: string;
  status: 'pending' | 'running' | 'completed' | 'failed' | 'stopped';
  current_epoch: number;
  total_epochs: number;
  progress: number;
  loss_history: EpochLossPoint[];
  device: string;
  error_message?: string | null;
  created_at: string;
  completed_at?: string | null;
}

export interface ModelResponse {
  id: string;
  name: string;
  model_type: string;
  modality: string;
  dataset_id: string;
  status: string;
  hyperparameters: Record<string, any>;
  privacy_config: Record<string, any>;
  metrics: Record<string, any>;
  checkpoint_path?: string | null;
  created_at: string;
  updated_at: string;
}

export interface GenerateCohortRequest {
  model_id: string;
  name?: string;
  sample_count: number;
  condition_label?: string | null;
}

export interface GeneratedCohortResponse {
  id: string;
  name: string;
  model_id: string;
  source_dataset_id: string;
  modality: string;
  sample_count: number;
  file_size_bytes: number;
  generation_params: Record<string, any>;
  created_at: string;
}

export interface GeneratedCohortPreviewResponse {
  cohort_id: string;
  modality: string;
  columns: string[];
  rows: Record<string, any>[];
  images: { filename: string; label: string; url: string }[];
  total_samples: number;
}

export interface KSColumnResult {
  column: string;
  ks_statistic: number;
  p_value: number;
  p_value_bh?: number;
  wasserstein_distance?: number;
  passed: boolean;
  passed_bh?: boolean;
  real_mean: number;
  synthetic_mean: number;
  real_std: number;
  synthetic_std: number;
}

export interface BlindTestItem {
  item_id: string;
  index: number;
  pathology_label: string;
  url: string;
}

export interface BlindTestSampleResponse {
  available: boolean;
  reason?: string;
  session_id?: string;
  cohort_id?: string;
  cohort_name?: string;
  is_simulated_phantom?: boolean;
  total_items?: number;
  items: BlindTestItem[];
  cohorts: { id: string; name: string }[];
  history?: {
    session_id: string;
    cohort_name: string;
    correct: number;
    total: number;
    accuracy_pct: number;
    synthetic_mistaken_as_real_pct: number;
    verdict: string;
  }[];
}

export interface BlindTestSubmitResponse {
  session_id: string;
  cohort_id: string;
  cohort_name: string;
  is_simulated_phantom: boolean;
  correct: number;
  total: number;
  accuracy: number;
  accuracy_pct: number;
  synthetic_mistaken_as_real_pct: number;
  real_mistaken_as_synthetic_pct: number;
  verdict: string;
  breakdown: {
    index: number;
    item_id: string;
    pathology: string;
    true_source: string;
    reader_guess: string;
    correct: boolean;
  }[];
}

export interface PrivacyAuditMetrics {
  dp_enabled: boolean;
  achieved_epsilon?: number | null;
  target_epsilon?: number | null;
  delta?: number | null;
  budget_satisfied?: boolean;
  mean_dcr: number;
  min_dcr: number;
  nndr_mean: number;
  exact_match_count: number;
  reidentification_risk_pct: number;
  privacy_summary?: string;
  mia_dcr_auc?: number | null;
  mia_disc_auc?: number | null;
  mia_status?: string;
  compliance_status: string;
}

export interface EpsilonSweepRow {
  modality: string;
  dataset: string;
  epsilon_setting: string;
  epsilon_target: string;
  epsilon_achieved: string;
  budget_satisfied: string;
  tstr_accuracy: string;
  trtr_accuracy: string;
  ks_pass_rate_pct: string;
  correlation_mae: string;
  ssim_mean: string;
  fid_score: string;
  mia_dcr_auc: string;
  mia_disc_auc: string;
}

export interface EpsilonSweepResponse {
  available: boolean;
  rows: EpsilonSweepRow[];
}

export interface ClassifierSplitMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc?: number | null;
  confusion_matrix: number[][];
}

export interface ModelEvaluationSplits {
  train: ClassifierSplitMetrics;
  validation: ClassifierSplitMetrics;
  test: ClassifierSplitMetrics;
}

export interface RegimeEvaluation {
  selected_model: string;
  train: ClassifierSplitMetrics;
  validation: ClassifierSplitMetrics;
  test: ClassifierSplitMetrics;
  models: Record<string, ModelEvaluationSplits>;
}

export interface LeakageCheckSummary {
  train_rows?: number;
  val_rows?: number;
  test_rows?: number;
  train_images?: number;
  val_images?: number;
  test_images?: number;
  synthetic_rows?: number;
  synthetic_images?: number;
  train_test_overlap: number;
  test_unseen_during_training: boolean;
}

export interface UtilityMetricsSummary {
  available: boolean;
  reason?: string;
  target_column?: string;
  class_labels?: string[];
  classifier_name?: string;
  trtr?: ClassifierSplitMetrics;
  tstr?: ClassifierSplitMetrics;
  augmented?: ClassifierSplitMetrics;
  regimes?: {
    trtr: RegimeEvaluation;
    tstr: RegimeEvaluation;
    augmented: RegimeEvaluation;
  };
  utility_retention_pct?: number;
  leakage_check?: LeakageCheckSummary;
}

export interface EvaluationResponse {
  id: string;
  cohort_id: string;
  source_dataset_id: string;
  model_id: string;
  modality: string;
  statistical_metrics: Record<string, any>;
  utility_metrics: UtilityMetricsSummary;
  privacy_metrics: PrivacyAuditMetrics;
  overall_score: number;
  created_at: string;
}

export interface ReportResponse {
  id: string;
  title: string;
  evaluation_id: string;
  cohort_id: string;
  markdown_content?: string | null;
  created_at: string;
}
