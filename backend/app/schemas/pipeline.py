from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class RuntimeInfoResponse(BaseModel):
    torch_version: str
    cuda_available: bool
    device: str
    device_name: str
    cpu_count: int


class TrainingStartRequest(BaseModel):
    dataset_id: str
    model_name: Optional[str] = None
    model_type: Literal["medgan", "ctgan", "tvae", "xray_dcgan"] = "medgan"
    target_column: Optional[str] = None
    epochs: int = Field(default=60, ge=5, le=300)
    batch_size: int = Field(default=32, ge=4, le=256)
    latent_dim: int = Field(default=64, ge=8, le=256)
    learning_rate: float = Field(default=3e-4, gt=1e-6, le=0.1)
    dp_enabled: bool = True
    target_epsilon: float = Field(default=3.0, gt=0.05, le=50.0)
    delta: float = Field(default=1e-5, gt=0.0, lt=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.05, le=10.0)


class EpochLossPoint(BaseModel):
    epoch: int
    ae_loss: Optional[float] = None
    g_loss: float
    d_loss: float
    val_loss: Optional[float] = None
    epsilon: Optional[float] = None
    grad_norm_d: Optional[float] = None
    grad_norm_g: Optional[float] = None
    noise_multiplier: Optional[float] = None
    clip_norm: Optional[float] = None
    lr: Optional[float] = None


class TrainingJobResponse(BaseModel):
    id: str
    title: str
    model_id: str
    dataset_id: str
    model_type: str
    status: str  # pending, running, completed, failed, stopped
    current_epoch: int
    total_epochs: int
    progress: float
    loss_history: List[EpochLossPoint] = Field(default_factory=list)
    device: str
    error_message: Optional[str] = None
    created_at: str
    completed_at: Optional[str] = None


class ModelResponse(BaseModel):
    id: str
    name: str
    model_type: str
    modality: str
    dataset_id: str
    status: str
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    privacy_config: Dict[str, Any] = Field(default_factory=dict)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    checkpoint_path: Optional[str] = None
    created_at: str
    updated_at: str


class GenerateCohortRequest(BaseModel):
    model_id: str
    name: Optional[str] = None
    sample_count: int = Field(default=200, ge=1, le=10000)
    condition_label: Optional[str] = None


class GeneratedCohortResponse(BaseModel):
    id: str
    name: str
    model_id: str
    source_dataset_id: str
    modality: str
    sample_count: int
    file_size_bytes: int
    generation_params: Dict[str, Any] = Field(default_factory=dict)
    created_at: str


class GeneratedCohortPreviewResponse(BaseModel):
    cohort_id: str
    modality: str
    columns: List[str] = Field(default_factory=list)
    rows: List[Dict[str, Any]] = Field(default_factory=list)
    images: List[Dict[str, str]] = Field(default_factory=list)
    total_samples: int


class EvaluationRequest(BaseModel):
    cohort_id: str
    target_column: Optional[str] = None


class KSColumnResult(BaseModel):
    column: str
    ks_statistic: float
    p_value: float
    passed: bool
    real_mean: float
    synthetic_mean: float
    real_std: float
    synthetic_std: float


class ClassifierBenchmark(BaseModel):
    accuracy: float
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float
    roc_auc: Optional[float] = None
    confusion_matrix: List[List[int]] = Field(default_factory=list)


class TSTRMetrics(BaseModel):
    target_column: str
    classifier_name: str
    trtr: ClassifierBenchmark
    tstr: ClassifierBenchmark
    augmented: ClassifierBenchmark
    utility_retention_pct: float


class ImagingMetrics(BaseModel):
    ssim_mean: float
    ssim_std: float
    fid_score: float
    images_evaluated: int
    target_ssim: float = 0.82
    target_fid: float = 15.0


class PrivacyAuditMetrics(BaseModel):
    dp_enabled: bool
    achieved_epsilon: Optional[float] = None
    target_epsilon: Optional[float] = None
    delta: Optional[float] = None
    budget_satisfied: bool = True
    mean_dcr: float
    min_dcr: float
    nndr_mean: float
    exact_match_count: int
    reidentification_risk_pct: float
    privacy_summary: str = ""
    mia_dcr_auc: Optional[float] = None
    mia_disc_auc: Optional[float] = None
    mia_status: str = "Not Evaluated"
    compliance_status: str


class EvaluationResponse(BaseModel):
    id: str
    cohort_id: str
    source_dataset_id: str
    model_id: str
    modality: str
    statistical_metrics: Dict[str, Any] = Field(default_factory=dict)
    utility_metrics: Dict[str, Any] = Field(default_factory=dict)
    privacy_metrics: PrivacyAuditMetrics
    overall_score: float
    created_at: str


class ReportGenerateRequest(BaseModel):
    evaluation_id: str
    title: Optional[str] = None


class ReportResponse(BaseModel):
    id: str
    title: str
    evaluation_id: str
    cohort_id: str
    markdown_content: Optional[str] = None
    created_at: str
