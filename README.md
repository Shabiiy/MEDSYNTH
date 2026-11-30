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

| Model Configuration | Privacy (ε) | TSTR Accuracy | TSTR ROC-AUC | KS Pass Rate | Corr MAE | Composite Score |
|---|---:|---:|---:|---:|---:|---:|
| **MedGAN (No-DP)** | Unbounded | 70.78% | 0.7583 | **66.7%** | 0.0799 | **91.3 / 100** |
| **MedGAN (DP ≤ 3.0)** (`evl_2346686f1d`) | `2.9995` | **75.97%** | **0.8322** | 33.3% | **0.0562** | **89.5 / 100** |
| **MedGAN (DP ≤ 1.5)** (`evl_d2eb1785fd`) | `1.4995` | **73.38%** | **0.8281** | 22.2% | 0.0745 | **86.9 / 100** |
| **CTGAN (Baseline)** | Unbounded | 69.48% | 0.7537 | 0.0% | 0.1434 | 79.9 / 100 |
| **TVAE (Baseline)** | Unbounded | 68.18% | 0.7452 | 11.1% | 0.0674 | 82.3 / 100 |

*Real baseline TRTR accuracy: `74.68%` (Val-selected `RandomForest`, `AUC 0.8239`), and Real + DP-MedGAN (`ε = 1.4995`) Augmented accuracy reaches `76.62%` (`AUC 0.8348`, `102.6%` of baseline).* Tightening DP noise further (`ε = 1.0`) degrades TSTR accuracy to `64.94%` (`Corr MAE = 0.2102`, see [`results/epsilon_sweep.csv`](results/epsilon_sweep.csv)), while keeping MIA AUCs near random `0.50` guessing (`DCR-MIA 0.5296`, `Disc-MIA 0.4745`).

### 5.2 Chest X-Ray 5-Seed Benchmark (**Simulated Phantom Benchmark**, `N_test = 300`, 100/class)

| Configuration | Regime | Achieved ε | Test Accuracy (Mean ± Std) | 95% Bootstrap CI | ROC-AUC | NN-SSIM | Intra MS-SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| `XRay-DCGAN (No-DP)` | TRTR | No-DP | 100.00% ± 0.00% | [100.0%, 100.0%] | 1.0000 | — | — |
| `XRay-DCGAN (No-DP)` | **TSTR** | No-DP | **83.47% ± 9.47%** | [76.00%, 91.67%] | 0.9892 | **0.8252** | 0.9797 |
| `XRay-DCGAN (DP <= 3.0)` | **TSTR** | `2.9995` | **85.53% ± 4.70%** | [81.20%, 89.47%] | 0.9769 | **0.8247** | 0.9979 |
| `XRay-DCGAN (DP <= 3.0)` | Augmented | `2.9995` | 100.00% ± 0.00% | [100.0%, 100.0%] | 1.0000 | — | — |

*(Showcase single-run `XRay-DCGAN` evaluation `evl_2b660c5a48`: Composite Score **`87.4 / 100`**, `NN-SSIM = 0.8266 ± 0.0128`, `FID proxy = 0.0868`, `TSTR = 87.00%`, `ROC-AUC = 0.9863`.)*

---

## 6. Project Deliverables on GitHub

- Final Project Report (PDF): [`MedSynth_Final_Project_Report.pdf`](MedSynth_Final_Project_Report.pdf)
- Final Project Report (Word): [`MedSynth_Project_Report final one.docx`](MedSynth_Project_Report%20final%20one.docx)
- Report Figures (`4.2`–`5.9`): [`final report screenshot/`](final%20report%20screenshot)
