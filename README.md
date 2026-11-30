# Scientific Image Forgery Detection via Self-Supervised Vision Transformers (DINOv2)

**Course Project:** Deep Learning & Computer Vision (Project II)  
**Task:** Pixel-Level Copy-Move Forgery Localization & Image-Level Tamper Classification  
**Target Domain:** Biomedical & Scientific Figures (~2,000 Retracted Papers)  

---

# 🚨 MANDATORY DECLARATION: CHANGES MADE TO OPEN-SOURCE BASELINE

> **Assignment Prompt Requirement:**  
> *"A few of the models are already available in the open source or from previous year. Mention clearly what changes have been made in those codes, if you are using one from open source or previous year."*

To satisfy this instruction rigorously and transparently, this section explicitly documents the origin of the base code, every architectural and algorithmic modification implemented, and the exact code-level differences between the open-source baseline and our final solution.

---

### 1. Baseline Model Provenance & Starting Code
* **Base Architecture Source:** Pretrained **DINOv2-Small (`dinov2_vits14`)** published by Meta AI Research (Facebook Research), accessed via PyTorch Hub (`torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`).
* **Original Open-Source Reference Pipeline:** Standard semantic segmentation baseline commonly used in previous years and open-source starter kernels:
  * Backbone: 100% frozen DINOv2-Small encoder (`requires_grad = False`).
  * Input Resolution: Default ImageNet $224 \times 224$ pixels ($16 \times 16$ patch grid = 256 tokens).
  * Segmentation Head: Naive 3-layer Convolutional Decoder (`Conv2d(384, 128) -> ReLU -> Conv2d(128, 64) -> ReLU -> Conv2d(64, 1)`) with bilinear upsampling.
  * Loss Function: Standard `torch.nn.BCEWithLogitsLoss()`.
  * Optimization: Single learning rate ($10^{-3}$) with AdamW.
  * Validation Metric / Checkpointing: Checkpointed naively on overall validation Dice score.
  * Post-Processing: Fixed thresholding at probability $p \ge 0.50$ with zero area filtering.

---

### 2. Side-by-Side Comparison: Open-Source Code vs. Our Modified Code

The table below provides a direct, component-by-component audit of the changes introduced in this work:

| Component | Standard Open-Source / Baseline Code | Our Modified & Implemented Code | Why This Change Was Necessary (Technical Justification) | Hold-Out Test Metric Impact |
| :--- | :--- | :--- | :--- | :--- |
| **1. Input Resolution** | $224 \times 224$ px ($16 \times 16$ patch grid, 256 tokens). | **$336 \times 336$ px** ($24 \times 24$ grid, 576 tokens) and **$518 \times 518$ px** ($37 \times 37$ grid, 1,369 tokens). | Western blot bands and microscopy cell forgeries are tiny (median forged area is only **2.71%** of image). At 224px, subtle duplications collapse into sub-token blurs. | Spatial detail increased by $2.25\times$ to $5.36\times$, preserving thin lane boundaries. |
| **2. Feature Representation & Self-Similarity** | Only uses local features from DINOv2 patch tokens passed through standard $3 \times 3$ convolutions. | **Custom Intra-Image Cosine Self-Similarity Module (`SelfSimilarityHead`):** Computes pairwise dot product across all patch tokens (`torch.bmm`), applies spatial neighborhood masking ($d \le 2.0$), extracts top-8 non-local match scores per patch, and concatenates them with ViT embeddings (384 + 8 = 392 channels). | Copy-move forgery duplicates content *across different locations in the same image*. Standard local convolutions are spatially blind to distant copies. Pairwise cosine similarity directly exposes cloned structures regardless of distance. | Directly enables detection of distant clones; lifted raw Forged Dice from **0.1130 $\to$ 0.2185**. |
| **3. Training Loss Function** | Pure `BCEWithLogitsLoss()`. | **Compound `BCEDiceLoss`:** $0.5 \cdot \mathcal{L}_{\text{BCE}} + 0.5 \cdot \mathcal{L}_{\text{SoftDice}}$. | Because $>97\%$ of pixels are authentic background, pure BCE suffers from catastrophic background collapse (predicting all zeros still yields 97%+ accuracy). Soft Dice directly penalizes boundary misalignment and forces non-zero predictions on small regions. | Eliminated the all-zero prediction trap; prevented gradient starvation on small masks. |
| **4. Backbone Training Strategy** | 100% Frozen backbone (`param.requires_grad = False` throughout). | **Targeted Partial Fine-Tuning:** Unfroze the **final 2 (and 4) ViT Transformer blocks** + `norm` layer using **Differential Learning Rates** ($10^{-4}$ for encoder, $10^{-3}$ for decoder) and **Cosine Annealing**. | DINOv2 was pre-trained on natural photographic images (LVD-142M). Biomedical scientific figures (grayscale gels, blot noise, fluorescent microscopy) have starkly different domain statistics. Unfreezing high-level self-attention layers adapts the model to scientific artifacts. | **Largest single breakthrough:** Forged Dice jumped from **0.1130 $\to$ 0.4370**, and Image-Level AUC jumped from **0.6094 $\to$ 0.8732**. |
| **5. Model Checkpointing Logic** | Checkpointed on highest raw Validation Dice. | Checkpointed on **Lowest Validation Loss (`val_loss`)**. | **Resolved the "Epoch 1 Trap":** In early epochs, an untrained model predicting near-empty masks scored artificially high on authentic images (Dice = 1.0), yielding high aggregate Dice despite learning zero forgery features. Saving on lowest validation loss ensured only genuine representations were preserved. | Prevented saving degenerate early models; guaranteed convergence of fine-tuned weights. |
| **6. Data Augmentation Pipeline** | Resize and ImageNet normalization only. | **Synchronous Coupled Augmentation:** Simultaneous random horizontal flips, vertical flips, and full 8-way dihedral rotations applied identically to both images and ground-truth masks. | Scientific figures are rotation- and orientation-invariant. Symmetrical augmentation doubled effective training diversity and prevented overfitting on the 3,431 training images. | Stabilized validation loss curves across extended training epochs. |
| **7. Inference Post-Processing** | Raw thresholding at $p \ge 0.50$; zero noise filtering. | **Validation-Tuned Gating & Area Filtering:** Grid-searched strictly on the validation set: elevated threshold to $p \ge 0.75$ and introduced a **500-pixel minimum connected component filter**. | At $p = 0.50$ without filtering, 1–2 stray noise pixels on an authentic image dropped that image's Dice score from $1.0$ to $0.0$, depressing Authentic Clean % to ~58%. | Boosted **Authentic Clean % from 58.48% $\to$ 86.33%**, driving **Overall Dice from 0.5065 $\to$ 0.5888** with zero data leakage. |
| **8. Test-Time Augmentation (TTA)** | Single-pass forward inference. | **Multi-Pass Inference (TTA):** 3-pass test-time averaging (original + horizontal flip + vertical flip) with inverse transform recombination. | Smooths out localized boundary noise and resolves borderline patch ambiguities. | Pushed peak Overall Dice to **0.6990**, Forged Dice to **0.5015**, and Authentic Clean % to **92.89%**. |

---

### 3. Detailed Code-Level Modifications

#### A. The Self-Similarity Module (Brand New PyTorch Layer)
In the open-source baseline, DINOv2 embeddings are piped directly into standard convolutional layers. We designed and implemented a novel `SelfSimilarityHead` in PyTorch that computes batch-wise non-local similarity:

```python
# ==============================================================================
# OUR CODE MODIFICATION: Intra-Image Patch Self-Similarity Module
# (Absent in standard open-source DINOv2 segmentation baselines)
# ==============================================================================
class SelfSimilarityHead(nn.Module):
    def __init__(self, embed_dim=384, top_k=8, grid_size=24, exclusion_radius=2.0):
        super().__init__()
        self.top_k = top_k
        self.grid_size = grid_size
        
        # Precompute spatial distance matrix to exclude trivial self-matches
        coords = torch.stack(torch.meshgrid(
            torch.arange(grid_size), torch.arange(grid_size), indexing='ij'
        ), dim=-1).reshape(-1, 2).float()
        dist_matrix = torch.cdist(coords, coords) # (N_patches, N_patches)
        # Mask out self and immediate neighbors (distance <= 2.0)
        self.register_buffer("spatial_mask", dist_matrix <= exclusion_radius)
        
    def forward(self, patch_tokens):
        # Normalize tokens for cosine similarity
        norm_tokens = F.normalize(patch_tokens, p=2, dim=-1) # (B, N, C)
        # Pairwise cosine similarity matrix: (B, N, N)
        sim_matrix = torch.bmm(norm_tokens, norm_tokens.transpose(1, 2))
        
        # Suppress local neighborhood to avoid self-matching
        sim_matrix = sim_matrix.masked_fill(self.spatial_mask.unsqueeze(0), -1.0)
        
        # Extract top-K non-local similarity scores per patch
        topk_sim, _ = torch.topk(sim_matrix, k=self.top_k, dim=-1) # (B, N, K)
        
        # Reshape to spatial feature map: (B, K, H_grid, W_grid)
        B, N, K = topk_sim.shape
        sim_features = topk_sim.permute(0, 2, 1).reshape(B, K, self.grid_size, self.grid_size)
        return sim_features
```

#### B. Differential Learning Rate & Partial Unfreezing Code
In the open-source baseline, all DINOv2 parameters have `requires_grad = False`. We modified the parameter groups to allow safe backpropagation into high-level attention layers:

```python
# ==============================================================================
# OUR CODE MODIFICATION: Targeted Partial Fine-Tuning & Differential Learning Rates
# ==============================================================================
# Freeze all early layers
for param in model.encoder.parameters():
    param.requires_grad = False

# Selectively unfreeze only the last 2 Transformer blocks and final LayerNorm
for block in model.encoder.blocks[-2:]:
    for param in block.parameters():
        param.requires_grad = True
for param in model.encoder.norm.parameters():
    param.requires_grad = True

# Separate parameter groups with 10x lower learning rate for encoder
optimizer = torch.optim.AdamW([
    {'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': 1e-4},
    {'params': model.decoder.parameters(), 'lr': 1e-3},
    {'params': model.sim_head.parameters(), 'lr': 1e-3}
], weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)
```

---

## 📌 Complete Project Table of Contents
1. [Project Overview & Motivation](#1-project-overview--motivation)
2. [Dataset Insights & The Extreme Imbalance Problem](#2-dataset-insights--the-extreme-imbalance-problem)
3. [Methodology: Step-by-Step Implementation](#3-methodology-step-by-step-implementation)
   - [Step 1: Leak-Free Visual Hash Splitting](#step-1-leak-free-visual-hash-splitting)
   - [Step 2: Designing Balanced Evaluation Metrics](#step-2-designing-balanced-evaluation-metrics)
   - [Step 3: PyTorch Data Ingestion & Preprocessing](#step-3-pytorch-data-ingestion--preprocessing)
   - [Step 4: Open-Source Baseline Model (Frozen DINOv2-S)](#step-4-open-source-baseline-model-frozen-dinov2-s)
   - [Step 5: Architectural Modification #1 (Self-Similarity & BCE-Dice Loss)](#step-5-architectural-modification-1-self-similarity--bce-dice-loss)
   - [Step 6: Architectural Modification #2 (Partial Fine-Tuning & Augmentation)](#step-6-architectural-modification-2-partial-fine-tuning--augmentation)
   - [Step 7: Architectural Modification #3 (Validation Post-Processing & Filtering)](#step-7-architectural-modification-3-validation-post-processing--filtering)
   - [Step 8: Advanced Extension (Native 518×518 Resolution & TTA)](#step-8-advanced-extension-native-518518-resolution--tta)
4. [Hold-Out Test Set Ablation Results](#4-hold-out-test-set-ablation-results)
5. [Visual Error Analysis](#5-visual-error-analysis)
6. [Repository Structure & Reproduction Guide](#6-repository-structure--reproduction-guide)

---

## 1. Project Overview & Motivation

Scientific image duplication—specifically copy-move forgery where Western blot bands, gel electrophoresis lanes, or microscopy cells are cloned or duplicated across panels—is one of the primary drivers of scientific misconduct and paper retractions. 

The objective of this project is to develop an automated computer vision system capable of:
1. **Pixel-Level Localization:** Generating a high-resolution binary segmentation mask indicating exactly which pixels were cloned/tampered.
2. **Image-Level Flagging:** Providing a calibrated confidence score to triage whether an entire figure is authentic or tampered.

We utilize a dataset derived from **~2,000 retracted scientific papers** comprising authentic and tampered figures with pixel-accurate ground-truth annotations.

---

## 2. Dataset Insights & The Extreme Imbalance Problem

During initial Exploratory Data Analysis (EDA), several unique characteristics of scientific imagery were identified:

* **Image-Level Distribution:** The dataset contains **5,128 figures** partitioned into **2,377 authentic figures (label 0)** and **2,751 forged figures (label 1)**.
* **Multi-Instance 3D Masks:** Masks for forged images are formatted as 3D NumPy arrays `(n_regions, H, W)`. Over **32% of forged images (882 images)** feature between 2 and 5 disjoint duplicated regions. We project these into a unified 2D ground-truth mask using:
  ```python
  mask_2d = mask_3d.max(axis=0).astype(np.uint8)
  ```
* **The Extreme Pixel Imbalance Challenge:**
  * While the dataset is balanced at the image level (~53.6% forged vs. 46.4% authentic), **forged pixels represent an extreme minority**.
  * The **median forged area covers only 2.71% of total image pixels**, and the lower quartile (25%) occupies **under 0.75%**.
  * *Why this matters:* Traditional pixel accuracy is completely misleading. A degenerate model that always predicts zero (all black / fully authentic) would achieve over **97% pixel accuracy** while completely failing to detect scientific fraud.

---

## 3. Methodology: Step-by-Step Implementation

### Step 1: Leak-Free Visual Hash Splitting
* **Why:** Scientific papers frequently include multiple panels from the same experiment or minor crops of identical control blots. If two near-identical figures are split across Train and Test sets, the model would simply memorize the image rather than learning forgery detection (Data Leakage).
* **How:**
  1. Generated an 8×8 grayscale Average Hash (`aHash`) for every image.
  2. Identified **582 near-duplicate visual clusters** covering **1,278 images (~25% of the dataset)**.
  3. Applied `StratifiedGroupKFold(n_splits=5)` grouping on the visual hash while stratifying by class and forgery size.
  4. Locked a strict split:
     * **Train Set (70%):** 3,431 images
     * **Validation Set (15%):** 844 images
     * **Hold-Out Test Set (15%):** 853 images
  5. Saved to `dataset_split.csv` to ensure all subsequent experiments were evaluated on identical, unbiased data.

---

### Step 2: Designing Balanced Evaluation Metrics
To prevent metric distortion from authentic background dominance, we implemented a dual-tier evaluation framework:

1. **Pixel-Level Localization (Segmentation):**
   * **Dice Score (Pixel-F1):** Measures spatial overlap between prediction $P$ and ground-truth $Y$:
     $$\text{Dice} = \frac{2 |P \cap Y|}{|P| + |Y|}$$
   * **Intersection-over-Union (IoU):** $\frac{|P \cap Y|}{|P \cup Y|}$.
   * **Boundary Handling for Authentic Images:** If both $P$ and $Y$ are empty, $\text{Dice} = 1.0$. If $Y$ is empty but $P$ has even a single false-positive pixel, $\text{Dice} = 0.0$.
   * **Decoupled Reporting:** We report **Overall Dice** alongside **Forged-only Dice** so that authentic 1.0 scores cannot mask poor localization performance.
2. **Image-Level Detection (Classification):**
   * Scored each image using maximum predicted pixel probability: $\text{score} = \max_{i,j}(P_{i,j})$.
   * Tracked **Precision, Recall, F1-Score, and ROC-AUC** across images.

---

### Step 3: PyTorch Data Ingestion & Preprocessing
* Built a custom `ForgeryDataset(Dataset)` handling dual authentic/forged routing.
* Normalization: Applied ImageNet channel means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]`.
* Mask Resampling: Resized masks using strictly `cv2.INTER_NEAREST` to prevent decimal edge blurring and maintain pristine binary values $\{0, 1\}$.
* Built decoupled `DataLoaders` with batch size 16 (shuffled for training, static for evaluation).

---

### Step 4: Open-Source Baseline Model (Frozen DINOv2-S)
* **Backbone:** Loaded Meta AI's pretrained `dinov2_vits14` via PyTorch Hub and completely froze all weights.
* **Decoder:** Attached a lightweight 3-layer convolutional segmentation head (`Conv2d -> ReLU -> Conv2d -> ReLU -> Conv2d`) upsampling $16 \times 16$ patch tokens to $224 \times 224$ via bilinear interpolation.
* **Loss & Optimization:** Trained for 10 epochs using pure `BCEWithLogitsLoss` and AdamW ($\text{lr} = 10^{-3}$).
* **Empirical Outcome & Diagnosis:**
  * Hold-Out Test Overall Dice was $0.4871$, but **Forged-only Dice was only $0.1130$** and Image-level ROC-AUC was **$0.6094$** (marginally better than random guessing).
  * *Diagnosis:* Overwhelmed by $>97\%$ background pixels, standard BCE caused gradient collapse towards zero. Frozen natural-image features failed to capture domain-specific biomedical textures.

---

### Step 5: Architectural Modification #1 (Self-Similarity & BCE-Dice Loss)
To overcome the baseline's blind spots, we introduced two fundamental enhancements:
1. **Resolution Scaling to $336 \times 336$:** Expanded patch grid from $16 \times 16 \to 24 \times 24$ ($2.25\times$ higher token density).
2. **Intra-Image Cosine Self-Similarity Module:** Computed all-to-all patch cosine similarity, suppressed self-matches ($d \le 2.0$), and extracted the top-8 highest non-local matches to feed into the decoder.
3. **Compound `BCEDiceLoss`:** Replaced pure BCE with $0.5 \cdot \text{BCE} + 0.5 \cdot \text{SoftDice}$.
* *Result & Discovery:* Forged Dice jumped from $0.1130 \to 0.2185$. However, checkpointing on raw Validation Dice triggered the "Epoch 1 Trap," where an un-converged model predicting near-empty masks scored artificially high on authentic figures.

---

### Step 6: Architectural Modification #2 (Partial Fine-Tuning & Augmentation)
To enable true representation learning:
1. **Checkpointing Fix:** Re-anchored checkpointing strictly to **Lowest Validation Loss**.
2. **Partial ViT Unfreezing:** Unfroze the final 2 Transformer blocks and `LayerNorm` using differential learning rates ($10^{-4}$ for encoder vs. $10^{-3}$ for decoder) with Cosine Annealing.
3. **Synchronous Flips:** Applied random dual-axis flips simultaneously to images and ground-truth masks.
* *Result:* **Massive breakthrough.** Forged Dice surged to **0.4370** ($4\times$ the baseline), and Image-level ROC-AUC climbed to **0.8732**.

---

### Step 7: Architectural Modification #3 (Validation Post-Processing & Filtering)
* At raw $0.50$ probability thresholds, isolated 1-to-2 pixel artifacts on authentic images dropped their Dice scores from $1.0$ to $0.0$, depressing Authentic Clean % to ~58%.
* Without re-training, we performed a systematic grid-search exclusively on the **Validation set**:
  * **Optimal Probability Threshold:** Raised from $0.50 \to 0.75$.
  * **Minimum Component Area Filter:** Zeroed out any predicted mask containing fewer than **500 contiguous positive pixels**.
* **Impact:** Suppressed false alarms on clean figures, driving **Authentic Clean % to 86.3%** and lifting **Overall Test Dice to 0.5888** while preserving strict generalization (Val Dice 0.5878 vs. Test Dice 0.5888).

---

### Step 8: Advanced Extension (Native 518×518 Resolution & TTA)
To evaluate the upper performance ceiling:
* Scaled to **native DINOv2 resolution ($518 \times 518$)**, producing a dense $37 \times 37$ patch grid (1,369 tokens).
* Unfroze the **last 4 Transformer blocks** with FP16 Automatic Mixed Precision (`torch.amp.autocast`) and gradient accumulation.
* Expanded training augmentations to full 8-way Dihedral group symmetries (rotations and flips).
* Applied **3-pass Test-Time Augmentation (TTA)** at inference (averaging predictions across original, horizontal flip, and vertical flip views).
* **Final Peak Metrics:** Overall Dice reached **0.6990**, Forged Dice reached **0.5015**, Authentic Clean % hit **92.89%**, and Image AUC reached **0.9216**.

---

## 4. Hold-Out Test Set Ablation Results

All models were evaluated on the identical, leak-free Hold-Out Test Set ($N = 853$ images; 395 authentic, 458 forged):

| Model / Milestone | Input Res | Overall Dice | Forged Dice | Forged IoU | Auth Clean % | Img F1 | Img AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Open-Source Baseline (Frozen DINOv2)** | $224 \times 224$ | 0.4871 | 0.1130 | 0.0894 | 86.84% | 0.6989 | 0.6094 |
| **1. Self-Similarity Head + BCE-Dice** | $336 \times 336$ | 0.3346 | 0.2185 | 0.1702 | 41.01% | 0.7061 | 0.6214 |
| **2. 2-Block Fine-Tuning + Flip Aug** | $336 \times 336$ | 0.5065 | **0.4370** | **0.3448** | 58.48% | **0.7877** | **0.8732** |
| **3. Validation Post-Processing (0.75, 500px)** | $336 \times 336$ | **0.5888** | 0.3542 | 0.2887 | **86.33%** | 0.7681 | **0.8732** |
| **4. Advanced Extension (518×518 + TTA)** | $518 \times 518$ | **0.6990** | **0.5015** | **0.4079** | **92.89%** | **0.8258** | **0.9216** |

---

## 5. Visual Error Analysis

To understand model behavior qualitatively, predictions were inspected across three distinct scenarios (`error_analysis.png`):

1. **Successful Localization (Best Catch):** For clean, non-local Western blot duplications and duplicated microscopy cell panels, the model generated sharp, highly congruent masks with individual Dice scores exceeding **0.95**.
2. **Missed Forgery (False Negative):** Sub-1% duplicated blot lanes with low local contrast or subtle geometric scaling fell below the 500-pixel post-processing area threshold.
3. **False Alarm (False Positive):** Periodic, repetitive textures on authentic microscopy or grid-pattern backgrounds occasionally triggered non-local similarity matching, causing residual false positives.

---

## 6. Repository Structure & Reproduction Guide

### Directory Organization
```text
.
├── README.md                              # Comprehensive project overview & documentation
├── scientific-image-forgery-detection.ipynb # Full executed notebook with complete outputs
├── Technical_Report.pdf                   # Formal academic coursework submission report
├── dataset_split.csv                      # Leak-free Train / Val / Test split index
├── ablation_results.csv                   # Hold-out test set performance comparison
└── error_analysis.png                     # Qualitative visual error analysis grid
```

### Quick Reproduction Steps
1. **Clone repository and install dependencies:**
   ```bash
   pip install torch torchvision timm albumentations opencv-python pillow imagehash scikit-learn pandas numpy matplotlib
   ```
2. **Verify Dataset Split:**
   * Load `dataset_split.csv` to ensure images are routed into the leak-free 70/15/15 partitions.
3. **Execute Training / Evaluation:**
   * Open `scientific-image-forgery-detection.ipynb` in Jupyter Notebook or Kaggle GPU environment.
   * Run cells sequentially to reproduce the DINOv2 baseline, feature enhancements, fine-tuning, and post-processing evaluation.
