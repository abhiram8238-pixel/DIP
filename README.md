# Face Morphing Detection Using Pixel-Level Digital Image Processing

A complete, explainable, pure **traditional Digital Image Processing (DIP)** forensic screening workstation and CLI pipeline that analyzes facial portraits for pixel-level artifacts associated with face morphing (e.g., landmark warping interpolation, alpha blending, over-smoothing, micro-texture loss, and boundary transitions).

> **Strict Project Constraint — Zero AI / ML / DL:**
> This project uses **no** Artificial Intelligence, Machine Learning, Deep Learning, CNNs, neural networks, TensorFlow, PyTorch, Scikit-learn, pretrained face recognition models, or cloud detection APIs. Every stage is 100% deterministic and mathematically explainable using classical spatial-domain DIP operations.

> **Forensic Screening Notice:**
> This system is a heuristic image-forensics screening tool intended for academic analysis and visual explainability. It is **not** scientifically validated proof of manipulation or authenticity and never claims certainty from the heuristic score alone.

---

## Technology Stack

Strictly limited to approved classical DIP and visualization libraries ([requirements.txt](requirements.txt)):

- **Python 3.12+**
- **OpenCV (`opencv-python>=4.10.0,<5.0`)** — Haar Cascade localization, spatial filtering, color spaces, Sobel/Canny/Laplacian operators, connected components, webcam capture
- **NumPy** — vectorized matrix math, RGB moments, 8-neighbor LBP computation, histogram distances
- **Matplotlib** — forensic distribution plots, heatmaps, multi-page A4 PDF generation (`PdfPages`)
- **Pillow** — format verification, EXIF orientation normalization, RGB decoding
- **Streamlit** — interactive dark-forensic web workstation (`app.py`)

---

## Project Architecture

```text
dip/
├── app.py                        # Dark-navy forensic Streamlit web workstation
├── main.py                       # CLI pipeline runner (image path, --camera, --manual-roi, PDF/JSON export)
├── requirements.txt              # Approved pure-DIP Python dependencies
├── README.md                     # Documentation, math foundations, and usage guide
├── .gitignore                    # Excludes venv, caches, local data/, generated PDFs
├── .streamlit/
│   └── config.toml               # Streamlit dark navy/cyan theme configuration
│
├── modules/
│   ├── preprocessing.py          # Module 2: Resizing, RGB/Gray, Histogram Eq/CLAHE, Gaussian, Median, Bilateral/NLM
│   ├── face_detection.py         # Module 3: Haar Cascade localization, IoU NMS, manual ROI fallback, 256x256 crop
│   ├── rgb_analysis.py           # Module 4: RGB histograms, moments, channel correlations, cross-region distances
│   ├── texture_analysis.py       # Module 5: Vectorized P=8,R=1 LBP, 59-bin uniform LBP, entropy, texture maps
│   ├── smoothness_analysis.py    # Module 6: Laplacian variance, 9x9 local variance, Gaussian blur decay, gradient magnitude
│   ├── region_analysis.py        # Module 7: 8-region anatomical partitioning, independent stats & status overlay
│   ├── edge_analysis.py          # Module 8: Sobel, adaptive Canny, Laplacian zero-crossings & boundary seam ratios
│   ├── morphing_analysis.py      # Module 9: Explainable weighted rule-based heuristic suspicion scoring
│   ├── pipeline.py               # Orchestrator linking Modules 1–9
│   └── reporting.py              # Module 10: 5-page A4 PDF report generator & JSON history ledger
│
├── utils/
│   ├── image_utils.py            # Module 1: Format/size/integrity checks, EXIF normalization, SHA-256, webcam, IoU
│   └── visualization.py          # Dark & light Matplotlib visual builders for UI and PDF reports
│
├── assets/
│   └── styles/
│       └── forensic.css          # Custom dark navy/charcoal & electric cyan UI theme
│
├── samples/
│   ├── generate_samples.py       # Deterministic synthetic phantom generator (no AI/ML)
│   ├── sample_genuine.png        # Natural micro-texture synthetic test portrait
│   └── sample_morphed_sim.png    # Simulated warp + alpha-blend + smoothing composite portrait
│
├── reports/                      # Archived PDF forensic reports and history.json
└── tests/
    └── test_dip_pipeline.py      # Automated unittest suite + AST zero-AI/ML compliance audit
```

---

## Installation & Setup

```bash
# 1. Clone the repository
git clone https://github.com/abhiram8238-pixel/DIP.git
cd DIP

# 2. Create and activate a Python 3.12 virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install approved dependencies
pip install -r requirements.txt
```

*(If `uv` is installed: `uv venv --python 3.12 venv && uv pip install --python venv/bin/python -r requirements.txt`.)*

---

## Execution Commands

### 1. Launch the Web Workstation (Streamlit)

```bash
./venv/bin/streamlit run app.py
```

Pages included in the application:
- **Dashboard:** KPI summary cards, total analyses counter, recent forensic history, quick upload, and 10-module overview.
- **Analysis Workspace:** JPG/JPEG/PNG upload, browser webcam capture, built-in sample fixtures, interactive Haar Cascade & preprocessing controls, manual ROI fallback sliders, before/after comparison grid, and MSE/PSNR metrics.
- **Results Dashboard:** Normalized heuristic suspicion score (`0–100`), risk tier badge, weighted indicator breakdown, flagged region explanations, and deep-dive tabs for RGB, LBP, Smoothness, Edges, 8-Region Anatomy, and Raw Telemetry.
- **Reports:** One-click 5-page A4 PDF report generation and download archive.

### 2. Run from Command Line (`main.py`)

```bash
# Analyze an image and generate a PDF report in reports/
./venv/bin/python main.py samples/sample_genuine.png

# Force manual OpenCV GUI ROI selection
./venv/bin/python main.py samples/sample_morphed_sim.png --manual-roi

# Capture from local webcam and export PDF + JSON telemetry
./venv/bin/python main.py --camera --pdf-out reports/webcam_report.pdf --json-out reports/webcam.json
```

### 3. Run Automated Verification & AI/ML Audit Tests

```bash
./venv/bin/python -m unittest discover -s tests -v
```

---

## Algorithms & Mathematical Foundations

### Module 1 & 2: Validation & Spatial Preprocessing
- **Validation:** Verifies `.jpg`/`.jpeg`/`.png` extensions and Pillow binary decoding, applies EXIF orientation transposition, enforces minimum `64x64` resolution and `20 MB` payload bounds, and computes a SHA-256 chain-of-custody digest.
- **Histogram Equalization & CLAHE:** Luminance-preserving enhancement in `YCrCb` color space so chromatic balance is preserved while local contrast improves.
- **Spatial Filtering & Residuals:** Compares raw resized (`256x256`) pixels against Gaussian low-pass (`G_sigma`), non-linear Median filtering, and edge-preserving Bilateral / Non-Local Means denoising using:
  $$\text{MSE} = \frac{1}{MN}\sum_{y,x}(I(y,x)-\hat{I}(y,x))^2, \quad \text{PSNR} = 10\log_{10}\left(\frac{255^2}{\text{MSE}}\right)$$

### Module 3: Haar Cascade Face Localization
- Uses Viola-Jones integral-image Haar feature cascades (`haarcascade_frontalface_default.xml` + `haarcascade_frontalface_alt2.xml` + `haarcascade_eye.xml`) on CLAHE-assisted grayscale.
- Duplicate detections across cascades are merged with Intersection-over-Union Non-Maximum Suppression ($\text{IoU} \ge 0.40$).
- Crops are extracted with `20%` square padding directly from unmodified raw RGB pixels (`256x256`) so preprocessing never masks pixel-level artifacts before measurement.

### Module 4: RGB Statistical Analysis
- Computes per-channel empirical PDFs $p_c(k)$, mean $\mu_c$, variance $\sigma_c^2$, standard deviation $\sigma_c$, skewness, excess kurtosis, Shannon entropy $H_c = -\sum p_c(k)\log_2 p_c(k)$, and inter-channel Pearson correlations ($r_{RG}, r_{GB}, r_{RB}$).
- Measures cross-region distribution shifts (Left vs. Right, Upper vs. Lower, Inner Core vs. Outer Boundary) via Chi-Square and Bhattacharyya histogram distances:
  $$D_{\chi^2}(P, Q) = \frac{1}{2}\sum_{k=0}^{255} \frac{(P(k) - Q(k))^2}{P(k) + Q(k) + \epsilon}$$

### Module 5: Local Binary Patterns (LBP) Texture Forensics
- Vectorized 8-neighbor ($P=8, R=1$) binary encoding around center intensity $g_c$:
  $$\text{LBP}_{8,1}(x_c, y_c) = \sum_{p=0}^{7} s(g_p - g_c)\,2^p, \quad s(u) = \begin{cases} 1 & u \ge 0 \\ 0 & u < 0 \end{cases}$$
- Maps 256 codes to the **59-bin Uniform LBP histogram** (58 patterns with circular bitwise transitions $U \le 2$ plus 1 bin for non-uniform patterns). Blending and interpolation attenuate subtle intensity reversals, decreasing uniform Shannon entropy and increasing monotonic extrema codes (`0` and `255`).

### Module 6: Smoothness & Gaussian Blur-Loss Analysis
- **Local Intensity Variance:** Fast $9 \times 9$ box-filter computation $\text{Var}_{\text{local}}(I) = E[I^2] - (E[I])^2$, computing scale-invariant flat-pixel ratios relative to facial core contrast.
- **Normalized Laplacian Variance & Blur Decay:** Applies the discrete 2D Laplacian $\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$ before and after Gaussian smoothing ($\sigma = 1.5$). Genuine sharp portraits exhibit substantial high-frequency drop under additional blurring; pre-smoothed morphed faces already lack high-frequency energy:
  $$\text{Blur Attenuation Ratio} = \frac{\text{Var}(\nabla^2 I_{\text{core}}) - \text{Var}(\nabla^2 (G_{1.5} * I_{\text{core}}))}{\text{Var}(\nabla^2 I_{\text{core}})}$$

### Module 7: 8-Region Anatomical Partitioning
- Partitions the `256x256` face crop (optionally eye-anchored using Haar eye detections) into **Forehead, Left Eye, Right Eye, Nose, Left Cheek, Right Cheek, Mouth, and Chin**.
- Computes independent RGB, LBP, smoothness, and edge metrics per region and renders a color-coded status overlay (`NORMAL` green, `WATCH` amber, `FLAGGED` red).

### Module 8: Classical Edge & Seam Continuity
- Computes **Sobel** gradient magnitude $\sqrt{G_x^2 + G_y^2}$, **Canny** double-threshold edges (fixed + median-adaptive), **Laplacian zero-crossings**, 8-connected edge component continuity lengths, and boundary-ring vs. facial-interior gradient transition ratios.

### Module 9: Explainable Heuristic Scoring Weights
Combines 6 bounded piecewise-linear normalized indicators (no trained weights):

| Indicator | Weight | Key DIP Measurements |
|---|---:|---|
| High-Frequency & Laplacian Decay | `0.24` | `core_lap_var_normalized`, `blur_attenuation_ratio` |
| Local Intensity Variance & Flatness | `0.20` | `flat_pixel_ratio`, `block_lap_var_cv` |
| LBP Micro-Texture Entropy & Extrema | `0.20` | `core_lbp_entropy_59`, `flat_extrema_ratio`, `core_vs_border_59` |
| RGB Cross-Region & Spread Consistency | `0.14` | `core_boundary_chi2`, `mean_channel_std`, `cheek_bilateral_chi2` |
| Edge Zero-Crossings & Seam Transition | `0.12` | `interior_zero_crossing_density`, `boundary_transition_ratio`, `edge_short_fragment_ratio` |
| Anatomical Region Smoothness Disparity | `0.10` | `flagged_region_count`, `watch_region_count`, `skin_to_structural_lap_ratio` |

Risk Tiers: `0–32` **Low Heuristic Suspicion** · `32–58` **Moderate Heuristic Anomaly** · `58–100` **Elevated Morphing Indicators**.

---

## Future Work Standard

All future extensions to this repository must adhere to the **Classical DIP Blueprint**:
1. Preserve strict separation between pure image-processing modules (`modules/`, `utils/`) and presentation (`app.py`, `main.py`).
2. Reject all AI/ML/DL frameworks (`tests/test_dip_pipeline.py` enforces this via automated AST scanning).
3. Candidate classical extensions include 2D FFT radial power-spectrum slope analysis, Error Level Analysis (ELA) JPEG recompression residuals, and spatial PRNU noise-pattern correlation — all strictly explainable without predictive classifiers.
