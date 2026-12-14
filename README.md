# Face Morphing Detection — Classical RGB Digital Image Processing

A transparent, classical Digital Image Processing (DIP) screening system that inspects face images for pixel-level morphing clues using **8-bit RGB colour statistics, per-channel 3x3 Local Binary Patterns (LBP), and block-level smoothness rules**—with **zero AI/ML/DL**, **zero Pillow (`PIL`)**, and **no grayscale conversion anywhere in the pipeline**.

> **Screening Disclaimer:**
> All flags and rankings reflect heuristic pixel-level colour, texture, and smoothness measurements for human forensic review. This system **never** issues a final verdict or proof of authenticity/manipulation.

---

## 1. Strict Stack & Architecture (5 Modules)

Approved libraries only ([`requirements.txt`](requirements.txt)):
- **Python 3**
- **OpenCV (`cv2`)**
- **NumPy**
- **Matplotlib**
- **Streamlit** (optional lightweight UI shell)

```text
dip/
├── app.py                              # Lightweight Streamlit UI shell
├── main.py                             # CLI runner (single image + dataset dev/eval split)
├── requirements.txt                    # opencv-python, numpy, matplotlib, streamlit
├── README.md                           # Viva-ready formulas, evaluation & sensitivity guide
├── modules/
│   ├── input_validation.py             # Module 1: Format, size, 8-bit RGB depth checks
│   ├── colour_preprocessing.py         # Module 2: Face localization, 256x256 crop/resize, RGB filters & 4x4 grid
│   ├── histogram_analysis.py           # Module 3: Whole-face & per-block R/G/B histograms, occupied bins & entropy
│   ├── lbp_texture.py                  # Module 4: Manual 3x3 LBP per R/G/B channel, histograms & texture maps
│   └── rule_reporting.py               # Module 5: Per-block RGB smoothness rules, block ranking, PDF & dev/eval split
├── dataset/
│   ├── build_dataset.py                # Deterministic 40-image PNG+JPG benchmark generator (no ML)
│   ├── genuine/                        # 20 labelled genuine RGB portraits
│   └── morphed/                        # 20 labelled morphed RGB portraits (retouched, oval, smoothed)
├── samples/
│   ├── generate_dataset.py             # Quick 18-image synthetic genuine/ & morphed/ fixtures
│   ├── genuine/                        # 6 quick genuine samples
│   └── morphed/                        # 12 quick morphed samples (smoothed & subtle clean blends)
├── reports/                            # Exported visual PDF screening reports
└── tests/
    └── test_dip_synopsis.py            # Automated tests + strict stack/no-grayscale/no-AI audit
```

---

## 2. How Each Module Works (Documented Formulas for Viva)

### Module 1 — Input & Validation (`modules/input_validation.py`)
- Verifies `.jpg`/`.jpeg`/`.png` extension, JPEG/PNG magic signature (`FF D8 FF` / `89 50 4E 47`), and file size ($\le 20\text{ MB}$).
- Decodes via `cv2.imdecode(..., cv2.IMREAD_UNCHANGED)` to enforce strict **8-bit (`uint8`) 3-channel RGB** format; rejects corrupted streams, 16-bit files, tiny dimensions ($< 64\times 64$), and 1-channel grayscale images.

### Module 2 — Colour Preprocessing (`modules/colour_preprocessing.py`)
- Preserves **8-bit RGB throughout** (no `COLOR_*2GRAY` anywhere).
- Locates the face bounding box directly on the 3-channel RGB image using OpenCV's frontal cascades (with IoU Non-Maximum Suppression, multi-face selector, and manual ROI coordinate fallback).
- Crops with `20%` square padding from unmodified raw pixels and resizes to `256x256` RGB, partitioning into a $4\times 4$ grid of $16$ non-overlapping $64\times 64$ blocks.
- Generates Before/After RGB comparison views (per-channel CLAHE, Gaussian blur, Median filter, Bilateral filter, and noise residual) while keeping measurements strictly on raw cropped pixels.

### Module 3 — Whole-Face & Block RGB Histogram Analysis (`modules/histogram_analysis.py`)
Computed separately for each channel $c \in \{R, G, B\}$ on the whole face and on each of the $16$ blocks $b$:
- **256-bin probability distribution:** $p_{b,c}(k) = H_{b,c}(k) / N_b$
- **Occupied-Bin Fraction:**
  $$\text{OccFrac}_{b,c} = \frac{|\{k \in [0, 255] : H_{b,c}(k) > 0\}|}{256}$$
- **Shannon Entropy (bits):**
  $$E_{b,c} = -\sum_{k : p_{b,c}(k) > 0} p_{b,c}(k)\log_2 p_{b,c}(k)$$
- **Why it helps:** Alpha-blending two faces averages intensities toward the middle of the distribution, shrinking pixel spread and lowering occupied-bin counts and block entropy.

### Module 4 — Manual 3x3 LBP Per Colour Channel (`modules/lbp_texture.py`)
Instead of converting to grayscale, **3x3 Local Binary Patterns** are computed independently on the **Red, Green, and Blue** channels:
$$\text{LBP}_c(x, y) = \sum_{p=0}^{7} s(I_c(x_p, y_p) - I_c(x, y))\cdot 2^p, \quad s(u)=\begin{cases}1 & u \ge 0 \\ 0 & u < 0\end{cases}$$
- Outputs per-channel LBP maps stacked into an RGB composite LBP texture image (`lbp_rgb_map`).
- Computes per-block **59-bin Uniform LBP histograms** (58 uniform codes with $\le 2$ circular bit transitions + 1 non-uniform bin), **LBP entropy**, and **monotonic extrema ratio** ($p(0) + p(255)$).
- **Why it helps:** Warping and blending smooth out fine skin pores across RGB channels, reducing 59-bin LBP entropy and increasing monotonic extrema codes (`0` and `255`).

### Module 5 — Block Ranking, Visual Reporting & Dev/Eval Discipline (`modules/rule_reporting.py`)
For each block $b \in \{1\dots 16\}$, computes RGB smoothness and edge-doubling indicators across R, G, and B channels:
1. **Normalized RGB Laplacian Variance:** $\frac{\text{mean}_{c\in\{R,G,B\}}\text{Var}(\nabla^2 I_{b,c})}{\text{Var}_{\text{core}}}$
2. **RGB $3\times 3$ Median Micro-Residual:** $\frac{\text{mean}_{c\in\{R,G,B\}} |I_{b,c} - \text{Median}_3(I_{b,c})|}{\text{Std}_{\text{core}}}$
3. **Multi-Scale Edge Sharpness:** $\frac{\text{mean}(|\nabla I_b|)}{\text{mean}(|\nabla (G_{7\times 7} * I_b)|)}$
4. **Contrast-Normalized Edge Zero-Crossing (Ghost) Ratio:** $\frac{\text{ZC}(\nabla^2 I_b) \cdot \text{Std}_{\text{core}}}{\text{mean}(|\nabla I_b|)}$
5. **RGB Local Intensity Variance ($9\times 9$ box filter):** $\text{Var}_{\text{local}}(I_c) = E[I_c^2] - (E[I_c])^2$, yielding the block **flat-pixel ratio**
6. **Block Suspicion Score ($0\text{–}100$):**
   $$S_b = 100 \times \left(0.32\cdot\text{SmoothnessDecay}_b + 0.20\cdot\text{Flatness}_b + 0.18\cdot\text{LBPTextureLoss}_b + 0.12\cdot\text{HistCompression}_b + 0.18\cdot\text{EdgeDoubling}_b\right)$$
- Ranks all 16 blocks descending by $S_b$, attaches supporting measurements per block, excludes outer studio corners when computing the overall screening score (`0.42 * FacialBlockMean + 0.25 * InnerPeak + 0.33 * CoreGlobalIndicator`), and exports a 4-page visual PDF report.

---

## 3. Running Locally & Evaluation Discipline

```bash
# Install strict stack
pip install -r requirements.txt

# Launch lightweight Streamlit UI
./venv/bin/streamlit run app.py

# Calibrate cutoff threshold (strictly on Dev split, zero ML) & evaluate on 40-image benchmark
./venv/bin/python main.py --calibrate dataset --calibration-file reports/calibration_profile.json

# Screen a single image via CLI using calibrated cutoff + save visual PDF report
./venv/bin/python main.py samples/morphed/morphed_01.png --calibration-file reports/calibration_profile.json

# Evaluate quick fixture dataset
./venv/bin/python main.py --evaluate samples

# Run unit tests + stack/no-grayscale/no-AI audit
./venv/bin/python -m unittest discover -s tests -v
```

### Classical Dataset Calibration Without ML (`evaluate_labelled_dataset`)
1. Splits `genuine/` and `morphed/` images deterministically into **Development** and **Evaluation** subsets.
2. Computes descriptive **Genuine Baseline Statistics** ($\mu, \sigma$ across the Dev genuine portraits — pure arithmetic, **no ML classifier, no SVM, no neural net, no gradient descent**).
3. Sweeps candidate 1D cutoff thresholds $\tau$ **strictly on Development** to minimize balanced error $\frac{1}{2}(\text{FAR} + \text{MissRate})$.
4. Applies the frozen threshold $\tau$ **unchanged on Evaluation** and reports **False-Alarm Rate (FAR)** and **Miss Rate** side-by-side against the uncalibrated default threshold (`46.0`).

### Known Sensitivity Limitations
- **Lighting:** Low or uneven illumination compresses raw pixel spread and alters block histogram entropy; normalization reduces global gain dependence, but deep shadows still raise flatness.
- **Compression:** Lossy JPEG quantization discards high-frequency micro-texture and creates discrete histogram gaps that can mimic smoothing.
- **Resizing:** Upsampling blurs micro-edges via interpolation, whereas downsampling removes natural pore detail.
- **Pose:** Head tilt or off-frontal angles shift facial features across the fixed $4\times 4$ block grid.
- **Clean Blends:** A naive alpha-blend morph without an extra blur pass retains micro-grain and mainly leaves faint doubled/ghosted contours and slight edge softening, yielding narrower margins against genuine photos; labelled threshold tuning (`--evaluate`) is recommended before deployment.
