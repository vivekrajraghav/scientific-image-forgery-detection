import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# Page Config & Constants
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Scientific Image Forgery Detector",
    page_icon="🔬",
    layout="wide",
)

IMG_SIZE = 518
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mod3_highres518_best.pth")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# -----------------------------------------------------------------------------
# Exact Model Architecture (Matches Notebook Section 9)
# -----------------------------------------------------------------------------
class SelfSimDINOv2(nn.Module):
    def __init__(self, top_k=8):
        super().__init__()
        self.top_k = top_k
        # pretrained=False skips downloading 84MB base weights since the checkpoint
        # already contains the full fine-tuned state_dict
        self.encoder = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14", pretrained=False
        )
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.decoder = nn.Sequential(
            nn.Conv2d(384 + top_k, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )


class HighResSelfSimDINOv2(SelfSimDINOv2):
    def __init__(self, top_k=8):
        super().__init__(top_k=top_k)

    def forward(self, x):
        B, C, H, W = x.shape
        grid_h, grid_w = H // 14, W // 14
        features = self.encoder.forward_features(x)["x_norm_patchtokens"]

        norm_feat = F.normalize(features, p=2, dim=-1)
        sim_matrix = torch.bmm(norm_feat, norm_feat.transpose(1, 2))

        coords = (
            torch.stack(
                torch.meshgrid(
                    torch.arange(grid_h, device=x.device),
                    torch.arange(grid_w, device=x.device),
                    indexing="ij",
                ),
                dim=-1,
            )
            .reshape(-1, 2)
            .float()
        )
        dist = torch.cdist(coords, coords)
        sim_matrix = sim_matrix.masked_fill((dist <= 2.0).unsqueeze(0), -1.0)

        topk_sim, _ = torch.topk(sim_matrix, k=self.top_k, dim=-1)
        feat_map = features.permute(0, 2, 1).reshape(B, 384, grid_h, grid_w)
        sim_map = topk_sim.permute(0, 2, 1).reshape(B, self.top_k, grid_h, grid_w)
        combined = torch.cat([feat_map, sim_map], dim=1)

        logits = self.decoder(combined)
        logits = F.interpolate(
            logits, size=(H, W), mode="bilinear", align_corners=False
        )
        return logits


# -----------------------------------------------------------------------------
# Cached Model Loader & Inference Helpers
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading DINOv2-Small Self-Similarity model...")
def load_model(weights_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HighResSelfSimDINOv2(top_k=8).to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


def preprocess_image(pil_img: Image.Image) -> torch.Tensor:
    resized = pil_img.convert("RGB").resize(
        (IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR
    )
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return torch.tensor(arr, dtype=torch.float32).unsqueeze(0)


def run_inference(model, device, img_tensor: torch.Tensor, use_tta: bool = True):
    img_tensor = img_tensor.to(device)
    with torch.no_grad():
        if use_tta:
            p_orig = torch.sigmoid(model(img_tensor))
            p_hflip = torch.flip(
                torch.sigmoid(model(torch.flip(img_tensor, dims=[3]))), dims=[3]
            )
            p_vflip = torch.flip(
                torch.sigmoid(model(torch.flip(img_tensor, dims=[2]))), dims=[2]
            )
            prob_map = ((p_orig + p_hflip + p_vflip) / 3.0).squeeze().cpu().numpy()
        else:
            prob_map = torch.sigmoid(model(img_tensor)).squeeze().cpu().numpy()
    return prob_map


def make_overlay(orig_rgb: np.ndarray, binary_mask: np.ndarray, alpha: float = 0.45):
    overlay = orig_rgb.copy().astype(np.float32)
    red_tint = np.zeros_like(overlay)
    red_tint[..., 0] = 255.0
    mask_bool = binary_mask > 0
    overlay[mask_bool] = (1 - alpha) * overlay[mask_bool] + alpha * red_tint[mask_bool]
    return overlay.astype(np.uint8)


# -----------------------------------------------------------------------------
# Sidebar Controls & with Optimal Defaults
# -----------------------------------------------------------------------------
threshold = 0.60      # Validation-tuned optimum (518x518 + TTA)
min_pixels = 300      # Minimum forged pixel area filter

st.sidebar.header("⚙️ Settings")
use_tta = st.sidebar.checkbox(
    "Enable 3-Pass TTA (Orig + H-Flip + V-Flip)",
    value=True,
    help="Averages predictions across 3 views for higher accuracy (uncheck for faster CPU inference).",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Model:** `HighResSelfSimDINOv2` (`dinov2_vits14`)  \n"
    f"**Active Threshold:** `{threshold:.2f}` | **Min Area:** `{min_pixels} px`  \n\n"
    "**Hold-Out Test Metrics:**  \n"
    "- Overall Dice: `0.6884`  \n"
    "- Image ROC-AUC: `0.9162`  \n"
    "- Authentic Clean Rate: `92.13%`"
)

# -----------------------------------------------------------------------------
# Main UI
# -----------------------------------------------------------------------------
st.title("🔬 Scientific Image Forgery Detection")
st.caption(
    "Detect and localize copy-move manipulations in scientific figures "
    "(microscopy, Western blots, gels) using DINOv2 + Intra-Image Patch Self-Similarity."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model checkpoint `{MODEL_PATH}` not found in the app directory. "
        "Download `mod3_highres518_best.pth` from your Kaggle output and place it next to `app.py`."
    )
    st.stop()

model, device = load_model(MODEL_PATH)

uploaded_file = st.file_uploader(
    "Upload a scientific figure (PNG, JPG, JPEG, TIF)",
    type=["png", "jpg", "jpeg", "tif", "tiff"],
)

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file).convert("RGB")
    resized_rgb = np.asarray(
        pil_img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    )

    with st.spinner(f"Running inference on {device.type.upper()}..."):
        img_tensor = preprocess_image(pil_img)
        prob_map = run_inference(model, device, img_tensor, use_tta=use_tta)

    # Apply validation-tuned post-processing
    binary_mask = (prob_map >= threshold).astype(np.float32)
    raw_px_count = int(binary_mask.sum())
    if raw_px_count < min_pixels:
        binary_mask[:] = 0.0

    final_px_count = int(binary_mask.sum())
    forged_pct = 100.0 * final_px_count / (IMG_SIZE * IMG_SIZE)
    max_conf = float(prob_map.max())
    is_forged = final_px_count > 0

    # Verdict Banner
    if is_forged:
        st.error(
            f"🚨 **FORGERY DETECTED** — Peak Confidence: `{max_conf:.2f}` | "
            f"Flagged Area: `{forged_pct:.2f}%` ({final_px_count:,} px)"
        )
    else:
        st.success(
            f"**AUTHENTIC (CLEAN)** — Peak Confidence: `{max_conf:.2f}` | "
            f"No regions exceeded threshold (`{threshold:.2f}`) and min area (`{min_pixels}` px)."
        )

    # 4-Panel Diagnostic Visualization
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.image(resized_rgb, caption="1. Input Figure (518×518)", use_container_width=True)

    with col2:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(prob_map, cmap="inferno", vmin=0, vmax=1)
        ax.axis("off")
        plt.tight_layout(pad=0)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption(f"2. Probability Heatmap (max={max_conf:.2f})")

    with col3:
        st.image(
            (binary_mask * 255).astype(np.uint8),
            caption=f"3. Binary Mask (th={threshold:.2f}, px≥{min_pixels})",
            use_container_width=True,
        )

    with col4:
        overlay_img = make_overlay(resized_rgb, binary_mask)
        st.image(overlay_img, caption="4. Forgery Overlay", use_container_width=True)
