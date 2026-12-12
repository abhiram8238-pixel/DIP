# Face Morphing Detection Using Traditional Digital Image Processing

> **30-Second Elevator Pitch (How to Explain This Project):**
> When two faces are morphed into one composite photo, software warps their facial landmarks together and averages (alpha-blends) their pixel values. Even if the result looks convincing to the naked eye, **blending acts like a smoothing filter at the pixel level**—it erases natural skin pores, reduces local pixel variance, alters micro-texture patterns, and leaves subtle edge mismatches around the face boundary.
> This application measures those exact pixel-level clues using **100% traditional Digital Image Processing (OpenCV, NumPy, Matplotlib, Pillow)**—**with zero AI, ML, or neural networks**—and combines them into a transparent **0–100 Heuristic Suspicion Score** with visual graphs and downloadable PDF reports.

> **Important Forensic Disclaimer:**
> This tool is a **heuristic screening aid**, not scientifically validated proof of tampering. Low lighting, beauty filters, or heavy JPEG compression can also smooth skin, so the score should always be interpreted alongside the graphs and explanations—never as absolute proof.

---

## 1. Quick Start & Commands

```bash
# 1. Create virtual environment (Python 3.12+) and install approved packages
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Launch the Dark Forensic Web Dashboard
./venv/bin/streamlit run app.py

# 3. Or run the CLI pipeline directly on an image or webcam
./venv/bin/python main.py samples/sample_genuine.png
./venv/bin/python main.py samples/sample_morphed_sim.png --manual-roi
./venv/bin/python main.py --camera

# 4. Run unit tests + automated Zero-AI/ML code audit
./venv/bin/python -m unittest discover -s tests -v
```

**Approved Tech Stack Only (`requirements.txt`):**
`Python 3` · `OpenCV (cv2)` · `NumPy` · `Matplotlib` · `Pillow` · `Streamlit`

---

## 2. How the 10-Step Pipeline Works (Plain English + Viva Math)

### Step 1 — Image Upload & Validation (`utils/image_utils.py`)
- **What happens:** Checks that the file is a valid `.jpg`, `.jpeg`, or `.png` under 20 MB, verifies it isn't corrupted using Pillow (`probe.verify()`), fixes phone camera rotation via EXIF orientation tags, checks minimum `64x64` resolution, converts to standard 8-bit `RGB`, and calculates a SHA-256 hash.
- **Why:** Prevents crashes on corrupt files and ensures every downstream calculation operates on clean `(H, W, 3)` `uint8` RGB pixels.

### Step 2 — Spatial Preprocessing (`modules/preprocessing.py`)
- **What happens:** Produces standard views for visual inspection (`Before & After`):
  1. **Resize** to `256x256` (`INTER_AREA` for shrinking, `INTER_CUBIC` for enlarging).
  2. **Grayscale conversion** (luminance $Y = 0.299R + 0.587G + 0.114B$).
  3. **Histogram Equalization & CLAHE** on the luminance (`Y`) channel in `YCrCb` space (improves local contrast without distorting skin colors).
  4. **Gaussian Blur** (linear low-pass filter), **Median Filter** (non-linear impulse noise remover), and **Bilateral Filter** (edge-preserving denoising) plus a **Noise Residual Map** ($|I - I_{\text{denoised}}|$).
- **Important Forensic Detail:** Preprocessing is used for *Before & After visual comparison* and *Haar detection assist*. **Pixel measurements (Steps 4–8) always run on the unmodified raw cropped RGB/grayscale pixels** so filtering never erases the evidence we are trying to measure!

### Step 3 — Face Localization with Haar Cascades (`modules/face_detection.py`)
- **What happens:** Runs OpenCV's Viola-Jones **Haar Cascade** detectors (`haarcascade_frontalface_default.xml` + `haarcascade_frontalface_alt2.xml` + `haarcascade_eye.xml`) on a CLAHE-enhanced grayscale image.
- **Duplicate suppression (IoU NMS):** If both cascades detect the same face, overlapping boxes with $\text{IoU} \ge 0.40$ are merged cleanly.
- **Multi-face & Manual Fallback:** If multiple faces appear, you can pick which face to inspect; if automatic detection misses a tilted/side face, manual `(X, Y, Width, Height)` sliders let you draw the box yourself.
- **Cropping:** Extracts the selected face with `20%` square padding and normalizes it to `256x256`.

### Step 4 — RGB Statistical Analysis (`modules/rgb_analysis.py`)
- **What happens:** Measures the Red, Green, and Blue pixel intensity distributions across the whole face and across regions (Left vs. Right, Upper vs. Lower, Inner Core vs. Outer Boundary).
- **Exact Math:**
  - Mean intensity $\mu_c$, standard deviation $\sigma_c$, variance $\sigma_c^2$, skewness, kurtosis, Shannon entropy $H_c = -\sum p_c(k)\log_2 p_c(k)$, and inter-channel correlations ($r_{RG}, r_{GB}, r_{RB}$).
  - **Chi-Square Histogram Distance** between two regions' color distributions $P$ and $Q$:
    $$D_{\chi^2}(P, Q) = \frac{1}{2}\sum_{k=0}^{255} \frac{(P(k) - Q(k))^2}{P(k) + Q(k) + \epsilon}$$
- **Why it catches morphing:** Averaging two faces compresses pixel variance ($\text{Var}(\frac{A+B}{2}) < \frac{\text{Var}(A)+\text{Var}(B)}{2}$ when imperfectly correlated), and pasting a blended face core onto a single target background creates color distribution shifts between the inner face and outer border.

### Step 5 — Manual LBP Texture Analysis (`modules/texture_analysis.py`)
- **What happens:** Computes **Local Binary Patterns (LBP)** in pure NumPy ($P=8$ neighbors at radius $R=1$).
- **Exact Math:** For every pixel $g_c$, compare its 8 surrounding pixels $g_0 \dots g_7$:
  $$\text{LBP}_{8,1}(x_c, y_c) = \sum_{p=0}^{7} s(g_p - g_c)\,2^p, \quad s(u) = \begin{cases} 1 & u \ge 0 \\ 0 & u < 0 \end{cases}$$
  We then map the 256 possible codes into the classic **59-bin Uniform LBP histogram** (58 patterns with $\le 2$ circular `0↔1` transitions representing clean edges/spots/corners, plus 1 bin for noisy non-uniform patterns) and build an **Active Micro-Texture Uniformity Map**.
- **Why it catches morphing:** Even if lighting changes, LBP only checks *greater-or-equal* (`>=`), so it is **invariant to uniform brightness shifts**. However, interpolation/blending smooths away tiny skin pores, causing:
  - **Lower 59-bin LBP Shannon entropy** (fewer diverse micro-patterns), and
  - **Higher monotonic extrema codes (`0` and `255`)** (flat regions where neighbors all drift monotonically).

### Step 6 — Smoothness Analysis (`modules/smoothness_analysis.py`)
- **What happens:** Measures how unnaturally smooth or airbrushed the facial core (`[0.18H:0.88H, 0.20W:0.80W]`) is using four classical metrics:
  1. **Normalized Laplacian Variance:** Discrete 2nd derivative $\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$. Divided by the core's intensity variance so dark/bright photos are judged fairly!
  2. **Local Intensity Variance ($9 \times 9$ window):** Computed instantaneously with box filters via $\text{Var}_{\text{local}}(I) = E[I^2] - (E[I])^2$. Counts the **flat pixel ratio** (pixels whose local variance is $< 2.5\%$ of facial core variance).
  3. **Gaussian Blur Attenuation Ratio (The "Second-Blur Test"):** Applies a $\sigma=1.5$ Gaussian blur to the face and measures how much Laplacian variance drops:
     $$\text{Blur Decay} = \frac{\text{Var}(\nabla^2 I_{\text{core}}) - \text{Var}(\nabla^2(G_{1.5} * I_{\text{core}}))}{\text{Var}(\nabla^2 I_{\text{core}})}$$
     *Intuition:* A real sharp photo has lots of high-frequency skin detail, so blurring it causes a **big drop**. An already-morphed face has *already lost* its fine detail during blending, so blurring it again causes a **smaller drop**!
  4. **Gradient Magnitude ($|\nabla I| = \sqrt{G_x^2 + G_y^2}$):** Measures average edge steepness across the skin.

### Step 7 — 8-Region Anatomical Analysis (`modules/region_analysis.py`)
- **What happens:** Splits the normalized `256x256` face into 8 regions (**Forehead, Left Eye, Right Eye, Nose, Left Cheek, Right Cheek, Mouth, Chin** — optionally anchored by Haar eye detections) and computes RGB, LBP, smoothness, and edge metrics independently on each zone.
- **Color-Coded Overlay:** Draws **Green (`NORMAL`)**, **Amber (`WATCH`)**, or **Red (`FLAGGED`)** boxes directly onto the face based on each region's relative deviation score, flatness, and LBP entropy drop.
- **Why it catches morphing:** Morphing often over-smooths large skin patches (cheeks/forehead) while keeping sharp edges around eyes and mouth, creating abnormal regional disparities.

### Step 8 — Classical Edge & Continuity Analysis (`modules/edge_analysis.py`)
- **What happens:** Runs three classic edge detectors:
  - **Sobel** (1st derivative gradient magnitude & angle),
  - **Canny** (double-threshold hysteresis with median-adaptive thresholds),
  - **Laplacian Zero-Crossings** (where $\nabla^2 I$ flips sign across adjacent pixels).
- **Continuity & Seam Flags:** Uses 8-connected component labeling (`cv2.connectedComponentsWithStats`) to measure edge contour length/fragmentation, compares interior zero-crossing density against a boundary ring around the jawline/hairline, and flags:
  - **Broken/fragmented contours** (many tiny disconnected edge fragments),
  - **Faded interior edges** (low core zero-crossing density), or
  - **Boundary transition jumps** (high boundary-to-interior Sobel energy ratio from blend seams).

### Step 9 — Explainable Rule-Based Scoring (`modules/scoring.py`)
- **What happens:** Combines 6 transparent mathematical indicators using fixed human-interpretable weights summing to `1.00` (zero machine learning):

| Indicator | Weight | Key Measurements Used |
|---|---:|---|
| 1. High-Frequency & Laplacian Decay | `0.24` | `core_lap_var_normalized`, `blur_attenuation_ratio` |
| 2. Local Intensity Variance & Flatness | `0.20` | `flat_pixel_ratio`, `block_lap_var_cv` |
| 3. LBP Micro-Texture Entropy & Extrema | `0.20` | `core_lbp_entropy_59`, `flat_extrema_ratio`, `core_vs_border_59` |
| 4. RGB Cross-Region & Spread Consistency | `0.14` | `core_boundary_chi2`, `mean_channel_std`, `cheek_bilateral_chi2` |
| 5. Edge Zero-Crossings & Seam Transition | `0.12` | `interior_zero_crossing_density`, `boundary_transition_ratio`, `edge_short_fragment_ratio` |
| 6. Anatomical Region Smoothness Disparity | `0.10` | `flagged_region_count`, `watch_region_count`, `skin_to_structural_lap_ratio` |

- **Score Tiers:** `0–32` **Low Heuristic Suspicion** · `32–58` **Moderate Heuristic Anomaly** · `58–100` **Elevated Morphing Indicators**.

### Step 10 — 5-Page PDF Report (`modules/reporting.py`)
- Generates a self-contained A4 PDF (`Matplotlib PdfPages`) with:
  1. Executive score, metadata + SHA-256, indicator breakdown bar chart, and disclaimer
  2. Original image, Haar localization, normalized crop, and 6-panel Before/After preprocessing grid
  3. RGB channel histograms, cross-region divergence, LBP maps, and 59-bin histogram
  4. Smoothness heatmaps, Sobel/Canny/Zero-Crossings edge maps, and edge continuity check
  5. 8-Region status overlay, complete regional table, and mathematical formulas

---

## 3. How to Read the Graphs in a Demo

- **Indicator Breakdown Bar Chart:** Green bars = normal range; Amber/Red bars = indicators pushing the score upward. Look at which bar is longest to know *why* the score changed.
- **RGB Channel Histogram:** Sharp, narrow spikes or big gaps between **Core vs Boundary** bars show distribution shifts across the face blend perimeter.
- **LBP Pattern Map & 59-Bin Histogram:** Healthy natural skin produces a spread-out histogram across many bins (higher entropy); smoothed/morphed skin spikes heavily in monotonic extrema bins (`0` and `255`) and looks dark/quiet in the **Active Micro-Texture Density** heatmap.
- **Smoothness Anomaly Map:** Brighter areas show regions with unusually low local pixel variance (over-smoothed patches).
- **8-Region Overlay:** Green boxes look consistent with the face's structural baseline; Amber/Red boxes show zones whose local flatness or LBP entropy dropped abnormally.

---

## 4. Viva Q&A Cheat Sheet

**Q1: Why use Haar Cascades instead of YOLO, MTCNN, or MediaPipe?**
> Haar Cascades use Viola-Jones integral-image rectangular intensity differences and AdaBoost cascade stages bundled natively in OpenCV—so they are 100% classical computer vision without deep neural networks or face-recognition embeddings.

**Q2: How do you compute local variance cleanly for every pixel without slow Python loops?**
> Using the algebraic identity $\text{Var}(X) = E[X^2] - (E[X])^2$ computed with two fast OpenCV `9x9` box filters (`cv2.boxFilter`), giving exact sliding-window variance in milliseconds.

**Q3: Why normalize Laplacian variance by core intensity variance?**
> Raw variance shrinks by $k^2$ if an image is dimly lit or low contrast. Dividing $\text{Var}(\nabla^2 I_{\text{core}})$ by $\text{Var}(I_{\text{core}})$ isolates structural sharpness from lighting brightness.

**Q4: Why do you ignore the outer background border when scoring facial smoothness?**
> The `20%` crop padding includes hair, clothing, and background edges. Measuring inside the facial interior core prevents background textures (like curtains or shirts) from distorting skin smoothness metrics.

**Q5: How do we know there is zero AI/ML anywhere in this codebase?**
> Every dependency in `requirements.txt` (`opencv-python`, `numpy`, `matplotlib`, `pillow`, `streamlit`) is purely numerical/visual, and `tests/test_dip_pipeline.py` runs an automated Python AST scan (`test_strict_no_ai_ml_dl_audit`) over every `.py` file to verify zero ML/DL imports exist.

---

## 5. Project Structure

```text
dip/
├── app.py                        # Dark navy/cyan Streamlit dashboard (Upload & Before/After, Results, Reports)
├── main.py                       # CLI pipeline runner (image file, --camera, --manual-roi, PDF/JSON export)
├── requirements.txt              # Pure classical DIP stack
├── README.md                     # Viva-ready documentation and math guide
├── .streamlit/config.toml        # Dark navy/charcoal theme defaults
├── assets/styles/forensic.css    # Electric blue/cyan dashboard styling
├── modules/
│   ├── preprocessing.py          # Step 2: resize, gray, CLAHE/hist eq, Gaussian/Median/Bilateral denoise
│   ├── face_detection.py         # Step 3: Haar Cascade detection, IoU NMS, manual ROI, 256x256 crop
│   ├── rgb_analysis.py           # Step 4: RGB histograms, moments, cross-region Chi-Square/Bhattacharyya
│   ├── texture_analysis.py       # Step 5: manual vectorized LBP (8,1), 59-bin uniform histogram, maps
│   ├── smoothness_analysis.py    # Step 6: Laplacian variance, 9x9 local variance, blur decay, gradient magnitude
│   ├── region_analysis.py        # Step 7: 8-region anatomical breakdown + color-coded overlay
│   ├── edge_analysis.py          # Step 8: Sobel, Canny, Laplacian zero-crossings + continuity flags
│   ├── scoring.py                # Step 9: weighted 0-100 rule-based heuristic score & explanations
│   ├── morphing_analysis.py      # Backwards-compatible re-export wrapper for scoring.py
│   ├── pipeline.py               # Orchestrator linking Steps 1-9
│   └── reporting.py              # Step 10: 5-page A4 PDF generator & history archive
├── utils/
│   ├── image_utils.py            # Step 1: format/corruption validation, EXIF transpose, SHA-256, webcam, IoU
│   └── visualization.py          # Dark & light Matplotlib charts for UI and PDF
├── samples/                      # Deterministic synthetic genuine & morphed-sim test portraits
├── reports/                      # Generated PDF reports & history.json (gitignored)
└── tests/
    └── test_dip_pipeline.py      # Unit tests, E2E verification, and AST Zero-AI/ML audit
```
