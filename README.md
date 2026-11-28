# MedSynth: Privacy-Preserving Generative Framework for Synthetic Medical Data

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/Frontend-React_19_TypeScript-61DAFB.svg?logo=react)](https://react.dev)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU_%2B_Auto_CUDA-EE4C2C.svg?logo=pytorch)](https://pytorch.org)
[![Privacy](https://img.shields.io/badge/Privacy-R%C3%A9nyi_DP--SGD-0F766E.svg)]()

> **Project Reference:** Visvesvaraya Technological University (VTU) B.E. Final-Year Project in Artificial Intelligence & Machine Learning.

---

## 1. Scope & Capabilities

**MedSynth** is an end-to-end privacy-preserving synthetic medical data engine (FastAPI backend on `127.0.0.1:8000` + React/TypeScript web dashboard) designed to generate shareable patient cohorts while mitigating memorization and membership inference risk:

- **Tabular EHR Synthesis (`MedGAN` + `CTGAN` / `TVAE` Baselines):** Autoencoder-paired conditional GAN with 17-knot smooth quantile transforms, biological-zero missingness auditing (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`), post-processing bounds/integer rounding, and side-by-side CTGAN & TVAE benchmarking.
- **Medical Imaging Synthesis (`XRayDCGAN`):** Conditional ICNR-initialized PixelShuffle + Replicate-Conv Generator paired with a Spectral-Normalized Projection & Auxiliary-Classifier Discriminator for 64×64 chest radiographs (`Normal`, `Pneumonia`, `Effusion`).
  - *Dataset Honesty Disclosure:* When real public Kaggle/NIH chest X-ray datasets are not uploaded via `.zip`, the built-in imaging benchmark uses a **Simulated Phantom Chest X-Ray Benchmark** (explicitly labeled across UI & reports).
- **Strict Differential Privacy (`DP-SGD`):** Analytical Rényi DP accounting with conservative pre-step stopping so **`achieved_epsilon <= target_epsilon`** strictly holds without budget overruns.
- **Privacy & Statistical Rigor:** DCR/NNDR distance checks, DCR-threshold & Discriminator Membership Inference Attack (MIA) AUCs, two-sample KS tests with Benjamini–Hochberg FDR correction, empirical 1-Wasserstein distance, categorical Jensen–Shannon divergence, Classifier Two-Sample Tests (C2ST), multi-seed imaging bootstrap 95% confidence intervals, and an interactive **Blind Real-vs-Synthetic Reader Test**.

---

## 2. System Architecture

```mermaid
flowchart LR
    U[Clinician / Researcher Dashboard\nReact + TypeScript :5173] -->|REST JSON| API[FastAPI Backend :8000]
    API --> DS[Dataset Lab & Biological-Zero Audit\n60/20/20 Stratified Split]
    DS --> TR[Generative Trainers\nMedGAN / CTGAN / TVAE / XRayDCGAN]
    TR -->|Optional DP-SGD| RDP[Renyi DP Accountant\nachieved_eps <= target_eps]
    TR --> GEN[Synthetic Cohort Generator\nClip + Round Post-Processing]
    GEN --> EV[Evaluation & Validation Engine\nKS + BH FDR, Wasserstein, JSD, C2ST\nTRTR/TSTR/Aug, NN-SSIM, FID, MS-SSIM]
    GEN --> PRV[Privacy & MIA Auditor\nDCR, NNDR, DCR-MIA AUC, Disc-MIA AUC]
    GEN --> BT[Blind Reader Test\nShuffled Real vs Synthetic Panel]
    EV --> RPT[Audit Report Exporter\nFormatted Tables, CSV, Print/PDF]
```

---

## 3. Setup & Deployment

### Option A: Local Setup (Windows / Linux / macOS)

1. **Backend (`backend/.venv`):**
   ```bash
   python -m venv backend/.venv
   # Windows PowerShell:
   .\backend\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source backend/.venv/bin/activate

   pip install -r backend/requirements.txt
   ```
2. **Start FastAPI Server:**
   ```bash
   uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
3. **Frontend (`frontend/`):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   Open [http://localhost:5173](http://localhost:5173).

### Option B: Docker Compose (CPU & Optional NVIDIA GPU)

- **CPU Deployment:**
  ```bash
  docker compose up --build backend frontend
  ```
- **NVIDIA GPU Deployment (`nvidia-container-toolkit` required):**
  ```bash
  docker compose --profile gpu up --build backend-gpu frontend
  ```

---

## 4. Reproducing All Experiments

All experiments use deterministic seeds from [`configs/experiment_config.yaml`](configs/experiment_config.yaml) and auto-select CUDA when available (CPU fallback supported everywhere):

```bash
# 1. Privacy-utility epsilon-sweep across Tabular PIMA & Imaging (saves results/epsilon_sweep.csv & .png)
python -u scripts/run_epsilon_sweep.py

# 2. Tabular PIMA baselines: MedGAN (No-DP), MedGAN (DP <= 3.0), CTGAN, TVAE (saves results/tabular_baselines.csv & medgan_dynamics.png)
python -u scripts/run_tabular_baselines.py

# 3. Enlarged 5-seed chest X-ray benchmark (300 held-out test images, 100/class) with 95% bootstrap CIs
python -u scripts/run_imaging_multiseed.py

# 4. Full unit & integration pytest suite
pytest -q
```

---

## 5. Experimental Results Summary

### 5.1 PIMA Indians Diabetes (`real_datasets/pima_indians_diabetes.csv`, Seed 42, Zero-Leakage 60/20/20 Split)

| Model Configuration | Privacy (ε) | TSTR Accuracy | TSTR ROC-AUC | KS Pass Rate | Corr MAE | D-Loss Std |
|---|---:|---:|---:|---:|---:|---:|
| **MedGAN (No-DP)** | Unbounded | **74.03%** | **0.8057** | **55.6%** | **0.0750** | 0.0100 |
| **MedGAN (DP ≤ 3.0)** | `2.9995` | 68.18% | 0.7665 | 11.1% | 0.3674 | 0.0037 |
| **CTGAN (Baseline)** | Unbounded | 69.48% | 0.7537 | 0.0% | 0.1434 | — |
| **TVAE (Baseline)** | Unbounded | 68.18% | 0.7452 | 11.1% | **0.0674** | — |

*Real baseline TRTR accuracy: `75.32%`.* Note the documented DP privacy–utility trade-off: adding calibrated Gaussian gradient noise (`ε ≤ 3.0`) protects individual membership (`DCR-MIA AUC = 0.5186–0.5548`, near random 0.50 guessing) at the cost of higher feature correlation drift (`Corr MAE 0.3674 vs 0.0750`).

### 5.2 Chest X-Ray 5-Seed Benchmark (**Simulated Phantom Benchmark**, `N_test = 300`, 100/class)

| Configuration | Regime | Achieved ε | Test Accuracy (Mean ± Std) | 95% Bootstrap CI | ROC-AUC | NN-SSIM | Intra MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| `XRay-DCGAN (No-DP)` | TRTR | No-DP | 100.00% ± 0.00% | [100.0%, 100.0%] | 1.0000 | — | — |
| `XRay-DCGAN (No-DP)` | **TSTR** | No-DP | **92.13% ± 4.91%** | [87.27%, 96.07%] | 0.9869 | 0.8273 | 0.9573 |
| `XRay-DCGAN (DP <= 3.0)` | **TSTR** | `2.9995` | **82.40% ± 9.96%** | [73.80%, 91.86%] | 0.9748 | 0.8276 | 0.9635 |
| `XRay-DCGAN (DP <= 3.0)` | Augmented | `2.9995` | 100.00% ± 0.00% | [100.0%, 100.0%] | 1.0000 | — | — |
