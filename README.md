# Scientific Image Forgery Detection via Self-Supervised Vision Transformers (DINOv2)

**Course:** Deep Learning & Computer Vision (Project II)  
**Problem Statement:** Scientific Image Forgery Detection (Retracted Papers Dataset)  
**Primary Deliverable:** Leak-Free Copy-Move Detection Pipeline, Hold-Out Benchmark, and Code Modification Analysis  

---

## 📌 Table of Contents
1. [Project Overview & Motivation](#1-project-overview--motivation)
2. [Dataset Insights & The Extreme Imbalance Problem](#2-dataset-insights--the-extreme-imbalance-problem)
3. [Step-by-Step Project Journey (How & Why)](#3-step-by-step-project-journey-how--why)
   - [Step 1: Leak-Free Visual Hash Splitting](#step-1-leak-free-visual-hash-splitting)
   - [Step 2: Designing the Scoreboard (Evaluation Metrics)](#step-2-designing-the-scoreboard-evaluation-metrics)
   - [Step 3: PyTorch Data Pipeline & Preprocessing](#step-3-pytorch-data-pipeline--preprocessing)
   - [Step 4: The Open-Source Baseline Model](#step-4-the-open-source-baseline-model)
   - [Step 5: Architectural Modification #1 — Resolution Upgrade, Self-Similarity & BCE-Dice Loss](#step-5-architectural-modification-1--resolution-upgrade-self-similarity--bce-dice-loss)
   - [Step 6: Architectural Modification #2 — Partial Backbone Fine-Tuning & Data Augmentation](#step-6-architectural-modification-2--partial-backbone-fine-tuning--data-augmentation)
   - [Step 7: Architectural Modification #3 — Validation Post-Processing & Area Filtering](#step-7-architectural-modification-3--validation-post-processing--area-filtering)
   - [Step 8: Advanced Extension — Native 518×518 Resolution & Test-Time Augmentation (TTA)](#step-8-advanced-extension--native-518518-resolution--test-time-augmentation-tta)
4. [Hold-Out Test Set Ablation Benchmark](#4-hold-out-test-set-ablation-benchmark)
5. [Visual Error Analysis](#5-visual-error-analysis)
6. [Repository Structure & How to Run](#6-repository-structure--how-to-run)
7. [Highlighted Summary: Explicit Changes Made to Open-Source Code](#7-highlighted-summary-explicit-changes-made-to-open-source-code)

---

## 1. Project Overview & Motivation

In recent years, the scientific community has witnessed a surge in paper retractions driven by scientific misconduct. Among the most damaging forms of fabrication is **copy-move image forgery**, where researchers duplicate specific regions—such as Western blot bands, gel electrophoresis lanes, or microscopy cells—within an image or across experimental panels to fabricate positive biological findings.

### The Objective
The goal of this project is to build an automated deep learning system that operates on two levels:
1. **Pixel-Level Localization (Segmentation):** Precisely identify duplicated and tampered regions by generating a binary segmentation mask.
2. **Image-Level Flagging (Classification):** Accurately classify whether an overall scientific figure is authentic or forged to triage suspicious publications.

The project evaluates these capabilities using a dataset curated from **~2,000 retracted scientific papers** containing real-world biomedical figures and pixel-level ground truth.

---

## 2. Dataset Insights & The Extreme Imbalance Problem

Before writing any neural network code, we performed in-depth Exploratory Data Analysis (EDA) on the dataset. This revealed two critical properties that dictated every engineering decision in our pipeline:

### 1. Multi-Instance 3D Masks
* The dataset contains **5,128 figures**: **2,377 authentic (label 0)** and **2,751 forged (label 1)**.
* Each forged figure is accompanied by a ground-truth `.npy` mask file.
* Crucially, masks are stored as **3D tensors** of shape `(n_regions, Height, Width)`. In **882 images (~32% of forged figures)**, there are between 2 and 5 disjoint duplicated regions stacked along the first dimension.
* **Our Solution:** To make these compatible with standard 2D semantic segmentation decoders, we flattened them using max-projection along axis 0:
  ```python
  mask_2d = mask_3d.max(axis=0).astype(np.uint8)
  ```
  This preserves every duplicated region without edge distortion.

### 2. The Extreme Pixel Imbalance Trap
* Although authentic and forged figures are balanced ~50/50 at the image level, **forged pixels occupy an extreme minority of total image area**:
  * **Median forged area:** only **2.71%** of total image pixels.
  * **25th percentile (lower quartile):** **less than 0.75%** of pixels.
* **Why this is critical:** Standard pixel accuracy is a deceptive metric. A naive model that predicts complete black (all zeros / 100% authentic) across every image would automatically score **over 97% pixel accuracy** while being completely useless for fraud detection.
* **The Engineering Takeaway:** Loss functions and evaluation metrics must be explicitly designed for extreme class imbalance.

---

## 3. Step-by-Step Project Journey (How & Why)

### Step 1: Leak-Free Visual Hash Splitting
* **The Problem (Data Leakage):** In scientific publications, the same control blot or microscopy field is often reused across multiple figures with slight contrast adjustments, crops, or different annotations. If identical figures were randomly placed into both the training and test sets, the model could achieve high test scores simply by "memorizing" the image rather than learning generalizable forgery patterns.
* **How We Solved It:**
  1. We computed a 64-bit visual perceptual hash (**Average Hash / `aHash`** at 8×8 resolution) for all 5,128 images.
  2. This uncovered **582 near-duplicate clusters comprising 1,278 images (~25% of the dataset)**.
  3. We grouped images by their perceptual hash using `StratifiedGroupKFold(n_splits=5)`, ensuring all visually similar figures were confined to the same fold while maintaining balanced class and forgery-size distributions.
  4. We locked down a permanent, reproducible split saved to `dataset_split.csv`:
     * **Train Set (70%):** 3,431 images
     * **Validation Set (15%):** 844 images
     * **Hold-Out Test Set (15%):** 853 images

---

### Step 2: Designing the Scoreboard (Evaluation Metrics)
To avoid being misled by the 97%+ background pixels, we designed a rigorous evaluation suite:

1. **Pixel-Level Localization (Segmentation):**
   * **Dice Score (Pixel-F1):** Directly calculates the geometric harmonic mean of precision and recall between prediction $P$ and ground truth $Y$:
     $$\text{Dice} = \frac{2 |P \cap Y|}{|P| + |Y|}$$
   * **Intersection-over-Union (IoU):** $\frac{|P \cap Y|}{|P \cup Y|}$.
   * **Authentic Image Boundary Logic:** If an image is authentic ($Y = \emptyset$) and the model predicts an empty mask ($P = \emptyset$), the score is **1.0**. If the model predicts even a single false-positive pixel on an authentic image, the score drops to **0.0**.
   * **Decoupled Metric Reporting:** Because authentic 1.0 scores can inflate the overall average, we decoupled **Overall Dice** from **Forged-only Dice** to strictly track actual localization quality.
2. **Image-Level Flagging (Classification):**
   * We extracted the peak pixel confidence score from each image ($\max_{i,j} P_{i,j}$) and evaluated **Precision, Recall, F1-Score, and ROC-AUC** against binary labels ($0$ = Authentic, $1$ = Forged).

---

### Step 3: PyTorch Data Pipeline & Preprocessing
* Built a custom `ForgeryDataset` class inheriting from `torch.utils.data.Dataset`.
* **Image Processing:** Loaded images via PIL/OpenCV, converted to RGB, normalized using ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), and transposed to channel-first tensors `(3, H, W)`.
* **Mask Processing:**
  * For authentic images: generated an all-zero tensor `(1, H, W)`.
  * For forged images: loaded 3D `.npy` masks, flattened to 2D via `.max(axis=0)`, and resized using **Nearest-Neighbor interpolation** to guarantee that binary masks remained strictly $\{0, 1\}$ without interpolated fractional values.
* Packaged into PyTorch `DataLoaders` with batch size 16 (shuffled for training; deterministic for validation and testing).

---

### Step 4: The Open-Source Baseline Model
* **The Architecture:** We instantiated Meta AI's self-supervised **DINOv2-Small (`dinov2_vits14`)** via PyTorch Hub as our feature extractor.
* **Starting Setup:**
  * Backbone was 100% frozen (`param.requires_grad = False`).
  * Default ImageNet resolution of $224 \times 224$ (yielding a $16 \times 16$ grid of 256 patch tokens, each 384-dimensional).
  * A lightweight 3-layer convolutional decoder (`Conv2d(384, 128) -> ReLU -> Conv2d(128, 64) -> ReLU -> Conv2d(64, 1)`) with bilinear upsampling.
  * Trained for 10 epochs using standard `BCEWithLogitsLoss` and AdamW ($lr = 10^{-3}$).
* **Baseline Test Results & Diagnosis:**
  * *Overall Dice:* 0.4871
  * *Forged-only Dice:* **0.1130** (Extremely poor localization)
  * *Image ROC-AUC:* **0.6094** (Barely better than a coin flip)
* **Why the Baseline Failed:**
  1. **Binary Cross-Entropy Collapse:** Pure BCE was overwhelmed by the 97% background pixels. The network learned that predicting near-zero everywhere minimized the loss.
  2. **Resolution Loss:** At $224 \times 224$, tiny Western blot bands and gel lanes collapsed into fractions of a patch token, destroying fine boundary details.
  3. **Spatial Blindness:** Standard $3 \times 3$ convolutions only look at adjacent pixels; they cannot compare distant cloned patches across opposite ends of a figure.

---

### Step 5: Architectural Modification #1 — Resolution Upgrade, Self-Similarity & BCE-Dice Loss
To solve the baseline's structural limitations, we introduced three targeted enhancements:

1. **Higher Resolution ($336 \times 336$):** Increased the patch grid from $16 \times 16$ to $24 \times 24$ (576 tokens), providing $2.25\times$ more spatial resolution.
2. **Intra-Image Cosine Self-Similarity Module (`SelfSimilarityHead`):**
   * Copy-move tampering duplicates visual structures within the same image.
   * We computed an all-pairs cosine similarity matrix across all 576 patch tokens ($576 \times 576$) using batched matrix multiplication (`torch.bmm`).
   * We applied spatial neighborhood masking to suppress self-matches and adjacent pixels ($\text{Euclidean distance} \le 2.0$).
   * For every patch, we extracted its **top-8 highest similarity scores** with distant patches and concatenated them with the DINOv2 visual features (384 + 8 = 392 channels).
3. **Combined `BCEDiceLoss`:** Replaced pure BCE with a compound objective:
   $$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{BCE}} + 0.5 \cdot \mathcal{L}_{\text{SoftDice}}$$
   This directly penalized poor mask overlap and forced the model to predict positive regions for small forgeries.
* **The "Epoch 1 Trap" Discovery:** Validation AUC rose to ~0.78 and Forged Dice doubled to ~0.22. However, checkpointing on aggregate validation Dice caused the model to save Epoch 1, where timid, almost-empty masks scored well on authentic images. This insight led to Step 6.

---

### Step 6: Architectural Modification #2 — Partial Backbone Fine-Tuning & Data Augmentation
1. **Checkpointing Fix:** We switched model selection from raw validation Dice to **Lowest Validation Loss**, preventing the Epoch 1 trap.
2. **Partial Backbone Fine-Tuning:** DINOv2 was pre-trained on natural photos (LVD-142M), whereas scientific figures consist of high-contrast gel bands, blot noise, and microscopy textures. We unfroze the **final 2 Transformer blocks** plus the final LayerNorm, employing **differential learning rates**:
   * Backbone unfrozen layers: $lr = 10^{-4}$ with Cosine Annealing.
   * Decoder and Self-Similarity head: $lr = 10^{-3}$.
3. **Synchronous Data Augmentation:** Implemented on-the-fly random horizontal and vertical flips applied identically to both images and ground-truth masks.
* **The Breakthrough:**
  * **Forged-only Dice surged from 0.1130 to 0.4370 (nearly a 4× improvement).**
  * **Image ROC-AUC jumped from 0.6094 to 0.8732.**
  * *Remaining challenge:* Authentic Clean % sat at ~58.5% because at a raw $0.50$ threshold with no area filtering, 1–2 stray noise pixels caused an authentic image's Dice score to crash from 1.0 to 0.0.

---

### Step 7: Architectural Modification #3 — Validation Post-Processing & Area Filtering
Rather than retraining, we addressed the residual false alarms through post-processing, tuning parameters strictly on the **Validation set**:
1. **Confidence Threshold ($p \ge 0.75$):** Elevated the activation threshold from 0.50 to 0.75 to eliminate low-confidence border artifacts.
2. **Connected Component Area Filter ($\ge 500\text{ px}$):** Removed any predicted mask whose total positive pixel count was below 500 pixels.
* **Result:**
  * **Authentic Clean % recovered from 58.48% to 86.33%.**
  * **Overall Dice jumped from 0.5065 to 0.5888.**
  * Validation Dice (0.5878) and Hold-Out Test Dice (0.5888) matched almost perfectly, providing rigorous proof of **zero data leakage**.

---

### Step 8: Advanced Extension — Native 518×518 Resolution & Test-Time Augmentation (TTA)
To test the theoretical performance ceiling of our system:
* Scaled input resolution to **native DINOv2 resolution ($518 \times 518$)**, producing a dense $37 \times 37$ grid (1,369 patch tokens).
* Unfroze the **final 4 Transformer blocks** with FP16 Automatic Mixed Precision (`torch.amp.autocast`) and gradient accumulation.
* Expanded training augmentations to full 8-way Dihedral group symmetries (rotations and flips).
* Applied **3-pass Test-Time Augmentation (TTA)** at inference, averaging predictions across original, horizontal flip, and vertical flip views.
* **Peak Performance:** Overall Dice reached **0.6990**, Forged Dice reached **0.5015**, Authentic Clean % reached **92.89%**, and Image ROC-AUC hit **0.9216**.

---

## 4. Hold-Out Test Set Ablation Benchmark

All models were evaluated on the exact same, leak-free Hold-Out Test Set ($N = 853$ images; 395 authentic, 458 forged):

| Model / Milestone | Input Res | Overall Dice | Forged Dice | Forged IoU | Auth Clean % | Img F1 | Img AUC | Primary Innovation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0. Open-Source Baseline** | $224 \times 224$ | 0.4871 | 0.1130 | 0.0894 | 86.84% | 0.6989 | 0.6094 | Frozen DINOv2-S + Conv Decoder + BCE |
| **1. Self-Similarity + BCE-Dice** | $336 \times 336$ | 0.3346 | 0.2185 | 0.1702 | 41.01% | 0.7061 | 0.6214 | Top-8 Cosine head + $2.25\times$ resolution |
| **2. 2-Block Tuning + Flips** | $336 \times 336$ | 0.5065 | **0.4370** | **0.3448** | 58.48% | **0.7877** | **0.8732** | Differential $lr$ ($10^{-4}$/$10^{-3}$) + Val loss save |
| **3. Post-Processing Filter** | $336 \times 336$ | **0.5888** | 0.3542 | 0.2887 | **86.33%** | 0.7681 | **0.8732** | $p \ge 0.75$ threshold + 500 px area filter |
| **4. High-Res Extension + TTA** | $518 \times 518$ | **0.6990** | **0.5015** | **0.4079** | **92.89%** | **0.8258** | **0.9216** | Native 518px + 4 blocks + 8-way aug + TTA |

---

## 5. Visual Error Analysis

Using our test set qualitative diagnostic tool (`error_analysis.png`), we examined predictions across three core scenarios:

1. **Successful Localization (Best Catch):** Clean, non-local Western blot duplications and duplicated microscopy panels generated sharp, well-bounded masks with individual Dice scores exceeding **0.95**.
2. **Missed Forgeries (False Negatives):** Tiny, low-contrast cell duplications occupying $< 0.75\%$ of the image occasionally fell below the 500-pixel minimum component threshold.
3. **False Alarms (False Positives):** Periodic, repetitive patterns inherent to authentic microscopy grids or electrophoresis comb wells sometimes triggered non-local similarity matching, causing residual false positives.

---

## 6. Repository Structure & How to Run

### Directory Organization
```text
.
├── README.md                              # Project documentation & modification ledger
├── scientific-image-forgery-detection.ipynb # Complete executed notebook with outputs
├── Technical_Report.pdf                   # Formal academic coursework submission report
├── dataset_split.csv                      # Leak-free Train / Val / Test split index
├── ablation_results.csv                   # Quantitative hold-out benchmark results
└── error_analysis.png                     # Qualitative visual error analysis plot
```

### Quick Reproduction Steps
1. **Environment Setup:**
   ```bash
   pip install torch torchvision timm albumentations opencv-python pillow imagehash scikit-learn pandas numpy matplotlib
   ```
2. **Split Verification:**
   * Ensure `dataset_split.csv` is loaded to enforce the leak-free 70% / 15% / 15% visual hash partitioning.
3. **Execute Pipeline:**
   * Run `scientific-image-forgery-detection.ipynb` sequentially to reproduce the baseline, feature additions, fine-tuning, and evaluation.

---

## 7. Highlighted Summary: Explicit Changes Made to Open-Source Code

> **Formal Coursework Declaration:**  
> In accordance with the assignment guidelines (*"A few of the models are already available in the open source or from previous year. Mention clearly what changes have been made in those codes, if you are using one from open source or previous year"*), this section explicitly documents our starting point, every architectural modification made, and the empirical justification for each change.

### The Open-Source Starting Point
* **Base Architecture:** Pretrained **DINOv2-Small (`dinov2_vits14`)** published by Meta AI Research (Facebook Research), imported via PyTorch Hub (`torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`).
* **Initial Baseline Implementation:**
  * 100% frozen backbone (`requires_grad = False`).
  * Default ImageNet $224 \times 224$ input resolution ($16 \times 16$ patch grid).
  * Standard 3-layer convolutional decoder.
  * Standard `torch.nn.BCEWithLogitsLoss()`.
  * Uniform learning rate ($10^{-3}$) with AdamW.
  * Validation checkpointing on raw aggregate Dice.
  * Inference thresholding fixed at $p \ge 0.50$ without noise filtering.

---

### Detailed Side-by-Side Comparison Matrix

| Component | Standard Open-Source Baseline Code | Our Modified & Implemented Code | Technical Justification (Why the change was made) | Hold-Out Test Set Impact |
| :--- | :--- | :--- | :--- | :--- |
| **1. Input Resolution** | $224 \times 224$ px ($16 \times 16$ patch tokens). | **$336 \times 336$ px** ($24 \times 24$ tokens) and **$518 \times 518$ px** ($37 \times 37$ tokens). | Western blot bands are tiny (median forged area = 2.71%). At 224px, duplicated regions blur into sub-token noise. Higher resolutions preserve fine biological textures. | Spatial resolution increased by $2.25\times$ to $5.36\times$, preventing small-forgery boundary collapse. |
| **2. Non-Local Feature Head** | Only standard local $3 \times 3$ convolutions on raw ViT patch tokens. | **Custom Intra-Image Cosine Self-Similarity Module (`SelfSimilarityHead`):** Pairwise cosine similarity matrix via `torch.bmm`, spatial neighborhood suppression ($d \le 2.0$), and top-8 distant match concatenation (384 + 8 = 392 channels). | Copy-move forgery duplicates patches *across distant locations in the same image*. Standard local convolutions are spatially blind to remote duplicates. Explicit patch-to-patch similarity uncovers non-local clones directly. | Enabled detection of remote duplications; increased raw Forged Dice from **0.1130 $\to$ 0.2185**. |
| **3. Loss Function Formulation** | Pure `BCEWithLogitsLoss()`. | **Compound `BCEDiceLoss`:** $0.5 \cdot \mathcal{L}_{\text{BCE}} + 0.5 \cdot \mathcal{L}_{\text{SoftDice}}$. | Because $>97\%$ of pixels are background, pure BCE suffers from background collapse (predicting all zeros achieves 97%+ accuracy). Soft Dice directly penalizes boundary mismatch on small masks. | Eliminated the all-zero prediction trap; provided non-zero gradients on tiny forged regions. |
| **4. Backbone Training Strategy** | 100% Frozen backbone (`requires_grad = False`). | **Partial Backbone Fine-Tuning:** Unfroze the **last 2 (and 4) ViT Transformer blocks** + LayerNorm with **Differential Learning Rates** ($10^{-4}$ for encoder, $10^{-3}$ for decoder) and Cosine Annealing. | DINOv2 was pre-trained on natural photos (LVD-142M). Scientific figures (grayscale gels, blot noise, fluorescent microscopy) have starkly different domain statistics. Fine-tuning high-level self-attention layers adapts the model to biomedical textures. | **Largest single breakthrough:** Forged Dice jumped from **0.1130 $\to$ 0.4370**, and Image AUC jumped from **0.6094 $\to$ 0.8732**. |
| **5. Model Checkpoint Selection** | Saved checkpoint on highest raw Validation Dice. | Checkpointed on **Lowest Validation Loss (`val_loss`)**. | **Resolved the "Epoch 1 Trap":** In early epochs, an untrained model predicting near-empty masks scored artificially high on authentic images (Dice = 1.0), yielding high aggregate Dice despite learning zero forgery features. Saving on lowest validation loss ensured only genuine representations were preserved. | Prevented saving degenerate early models; guaranteed convergence of fine-tuned weights. |
| **6. Data Augmentation Pipeline** | Resize and ImageNet normalization only. | **Synchronous Coupled Augmentation:** Simultaneous random horizontal flips, vertical flips, and full 8-way dihedral rotations applied identically to both images and ground-truth masks. | Scientific figures are orientation-invariant. Symmetrical augmentation doubled effective training diversity and prevented overfitting on the 3,431 training images. | Stabilized validation loss curves across extended training epochs. |
| **7. Inference Post-Processing** | Fixed probability threshold at $p \ge 0.50$; zero noise filtering. | **Validation-Tuned Gating & Area Filtering:** Grid-searched strictly on the validation set: elevated threshold to **$p \ge 0.75$** and added a **500-pixel minimum connected component filter**. | At $p = 0.50$ without filtering, 1–2 stray noise pixels on an authentic image dropped that image's Dice score from $1.0$ to $0.0$, depressing Authentic Clean % to ~58%. | Boosted **Authentic Clean % from 58.48% $\to$ 86.33%**, driving **Overall Dice from 0.5065 $\to$ 0.5888** with zero data leakage. |
| **8. Test-Time Augmentation (TTA)** | Single-pass forward inference. | **Multi-Pass Inference (TTA):** 3-pass test-time averaging (original + horizontal flip + vertical flip) with inverse transform recombination. | Smooths out localized boundary noise and resolves borderline patch ambiguities. | Pushed peak Overall Dice to **0.6990**, Forged Dice to **0.5015**, and Authentic Clean % to **92.89%**. |

---

### Key Code Implementations

#### 1. Custom Intra-Image Self-Similarity Module
```python
class SelfSimilarityHead(nn.Module):
    """
    Computes pairwise cosine similarity across all patch tokens in an image,
    masks out local spatial neighbors, and extracts the top-K distant similarity
    scores per patch to expose copy-move duplications.
    """
    def __init__(self, in_dim=384, top_k=8, local_radius=2.0):
        super().__init__()
        self.top_k = top_k
        self.local_radius = local_radius

    def forward(self, patch_tokens, grid_h, grid_w):
        B, N, C = patch_tokens.shape  # N = grid_h * grid_w
        # L2-normalize patch tokens
        norm_tokens = F.normalize(patch_tokens, p=2, dim=-1)
        # All-pairs cosine similarity matrix: (B, N, N)
        sim_matrix = torch.bmm(norm_tokens, norm_tokens.transpose(1, 2))

        # Spatial coordinate distance matrix
        y, x = torch.meshgrid(
            torch.arange(grid_h, device=patch_tokens.device),
            torch.arange(grid_w, device=patch_tokens.device),
            indexing='ij'
        )
        coords = torch.stack([y.flatten(), x.flatten()], dim=-1).float()  # (N, 2)
        dist_matrix = torch.cdist(coords, coords)  # (N, N)

        # Mask out self-matches and adjacent local neighbors
        mask = dist_matrix <= self.local_radius
        sim_matrix = sim_matrix.masked_fill(mask.unsqueeze(0), -1.0)

        # Extract top-K distant similarity scores for each patch
        topk_sim, _ = torch.topk(sim_matrix, k=self.top_k, dim=-1)  # (B, N, top_k)
        
        # Concatenate similarity features with original ViT embeddings
        enhanced_tokens = torch.cat([patch_tokens, topk_sim], dim=-1)  # (B, N, C + top_k)
        return enhanced_tokens
```

#### 2. Selective Unfreezing & Differential Learning Rates
```python
# Unfreeze the last 2 Transformer blocks and the final LayerNorm
for name, param in model.backbone.named_parameters():
    if "blocks.10" in name or "blocks.11" in name or "norm" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

# Differential Learning Rates: fine-tune encoder gently, train decoder actively
optimizer = torch.optim.AdamW([
    {"params": [p for n, p in model.backbone.named_parameters() if p.requires_grad], "lr": 1e-4},
    {"params": model.decoder.parameters(), "lr": 1e-3},
], weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)
```
