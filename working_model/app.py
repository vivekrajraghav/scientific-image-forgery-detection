import io
import os
from pathlib import Path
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
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mod3_highres518_best.pth"
DEMO_DIR = BASE_DIR / "demo_samples"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_THRESHOLD = 0.55
DEFAULT_MIN_PIXELS = 300


# -----------------------------------------------------------------------------
# Exact Model Architecture (HighResSelfSimDINOv2)
# -----------------------------------------------------------------------------
class SelfSimDINOv2(nn.Module):
    def __init__(self, top_k=8):
        super().__init__()
        self.top_k = top_k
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

    def _compute_patch_and_sim_maps(self, x):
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
        max_sim_grid = topk_sim[..., 0].reshape(B, grid_h, grid_w)
        combined = torch.cat([feat_map, sim_map], dim=1)
        return combined, max_sim_grid

    def forward(self, x):
        B, C, H, W = x.shape
        combined, _ = self._compute_patch_and_sim_maps(x)
        logits = self.decoder(combined)
        logits = F.interpolate(
            logits, size=(H, W), mode="bilinear", align_corners=False
        )
        return logits

    def forward_with_sim(self, x):
        B, C, H, W = x.shape
        combined, max_sim_grid = self._compute_patch_and_sim_maps(x)
        logits = self.decoder(combined)
        logits = F.interpolate(
            logits, size=(H, W), mode="bilinear", align_corners=False
        )
        sim_upsampled = F.interpolate(
            max_sim_grid.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
        ).squeeze(1)
        return logits, sim_upsampled


# -----------------------------------------------------------------------------
# Demo Sample Loader (Reads from demo_samples/ next to app.py)
# -----------------------------------------------------------------------------
def list_demo_samples(demo_dir: Path = DEMO_DIR) -> list[Path]:
    if not demo_dir.exists() or not demo_dir.is_dir():
        return []
    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    return sorted(
        [p for p in demo_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts]
    )


def format_demo_label(path: Path) -> str:
    stem = path.stem.lower()
    if stem.startswith("forged"):
        tag = "Forged Example"
    elif stem.startswith("authentic"):
        tag = "Authentic Example"
    else:
        tag = "Sample"
    return f"{tag} — {path.name}"


# -----------------------------------------------------------------------------
# Cached Model Loader & Inference Helpers
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading HighResSelfSimDINOv2 model...")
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
        logits_orig, sim_map_t = model.forward_with_sim(img_tensor)
        sim_map = sim_map_t.squeeze().cpu().numpy()

        if use_tta:
            p_orig = torch.sigmoid(logits_orig)
            p_hflip = torch.flip(
                torch.sigmoid(model(torch.flip(img_tensor, dims=[3]))), dims=[3]
            )
            p_vflip = torch.flip(
                torch.sigmoid(model(torch.flip(img_tensor, dims=[2]))), dims=[2]
            )
            prob_map = ((p_orig + p_hflip + p_vflip) / 3.0).squeeze().cpu().numpy()
        else:
            prob_map = torch.sigmoid(logits_orig).squeeze().cpu().numpy()

    return prob_map, sim_map


def make_overlay(orig_rgb: np.ndarray, binary_mask: np.ndarray, alpha: float = 0.45):
    overlay = orig_rgb.copy().astype(np.float32)
    red_tint = np.zeros_like(overlay)
    red_tint[..., 0] = 255.0
    mask_bool = binary_mask > 0
    overlay[mask_bool] = (1 - alpha) * overlay[mask_bool] + alpha * red_tint[mask_bool]
    return overlay.astype(np.uint8)


def numpy_to_png_bytes(rgb_arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_arr).save(buf, format="PNG")
    return buf.getvalue()


# -----------------------------------------------------------------------------
# Sidebar Controls & Optimal Defaults
# -----------------------------------------------------------------------------
threshold = DEFAULT_THRESHOLD
min_pixels = DEFAULT_MIN_PIXELS

st.sidebar.header("⚙️ Inference Settings")
use_tta = st.sidebar.checkbox(
    "Enable 3-Pass TTA (Orig + H-Flip + V-Flip)",
    value=True,
    help="Averages predictions across 3 views for higher accuracy (uncheck for faster CPU inference).",
)
show_sim = st.sidebar.checkbox(
    "Show Distant-Patch Self-Similarity Map",
    value=True,
    help="Displays max cosine similarity to distant patches (distance > 2.0 in the 37×37 DINOv2 grid).",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Model:** `HighResSelfSimDINOv2` (`dinov2_vits14`, `518×518`)  \n"
    f"**Post-Processing:** `th = {threshold:.2f}` | `min_area = {min_pixels} px`  \n\n"
    "**Hold-Out Test Metrics (`N = 853`):**  \n"
    "- Overall Dice: `0.6741`  \n"
    "- Forged Dice / IoU: `0.4335` / `0.3445`  \n"
    "- Image ROC-AUC: `0.9028`  \n"
    "- Authentic Clean Rate: `95.43%`"
)

# -----------------------------------------------------------------------------
# Main UI
# -----------------------------------------------------------------------------
st.title("🔬 Scientific Image Forgery Detection")
st.caption(
    "Detect and localize pixel-level copy-move manipulations in scientific figures "
    "(microscopy, Western blots, gels) using DINOv2 + Intra-Image Patch Self-Similarity."
)

if not MODEL_PATH.exists():
    st.error(
        f"Model checkpoint not found at `{MODEL_PATH}`. "
        "Place `mod3_highres518_best.pth` in the same folder as `app.py`."
    )
    st.stop()

model, device = load_model(str(MODEL_PATH))
demo_files = list_demo_samples(DEMO_DIR)

input_mode = st.radio(
    "Select Input Source",
    ["Upload Image", "Demo Sample (Hold-Out Test)"],
    horizontal=True,
)

active_pil_img = None
source_label = ""

if input_mode == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload a scientific figure (PNG, JPG, JPEG, TIF)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
    )
    if uploaded_file is not None:
        active_pil_img = Image.open(uploaded_file).convert("RGB")
        source_label = uploaded_file.name
else:
    if not demo_files:
        st.warning(
            f"No image files found in `{DEMO_DIR}`. Add PNG/JPG files there or switch to **Upload Image**."
        )
    else:
        selected_demo = st.selectbox(
            "Choose a Hold-Out Test Sample",
            demo_files,
            format_func=format_demo_label,
        )
        active_pil_img = Image.open(selected_demo).convert("RGB")
        source_label = selected_demo.name

if active_pil_img is not None:
    resized_rgb = np.asarray(
        active_pil_img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    )

    with st.spinner(f"Analyzing `{source_label}` on {device.type.upper()}..."):
        img_tensor = preprocess_image(active_pil_img)
        prob_map, sim_map = run_inference(model, device, img_tensor, use_tta=use_tta)

    # Apply validation-tuned post-processing
    binary_mask = (prob_map >= threshold).astype(np.float32)
    if int(binary_mask.sum()) < min_pixels:
        binary_mask[:] = 0.0

    final_px_count = int(binary_mask.sum())
    forged_pct = 100.0 * final_px_count / (IMG_SIZE * IMG_SIZE)
    max_conf = float(prob_map.max())
    max_sim = float(sim_map.max())
    is_forged = final_px_count > 0

    if is_forged:
        st.error(
            f"🚨 **FORGERY DETECTED** (`{source_label}`) — Peak Confidence: `{max_conf:.2f}` | "
            f"Flagged Area: `{forged_pct:.2f}%` (`{final_px_count:,}` px)"
        )
    else:
        st.success(
            f"✅ **AUTHENTIC / CLEAN** (`{source_label}`) — Peak Confidence: `{max_conf:.2f}` | "
            f"No region reached `threshold = {threshold:.2f}` with at least `{min_pixels}` px."
        )

    num_cols = 5 if show_sim else 4
    cols = st.columns(num_cols)

    with cols[0]:
        st.image(resized_rgb, caption="1. Input (518×518)", width="stretch")

    with cols[1]:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(prob_map, cmap="inferno", vmin=0, vmax=1)
        ax.axis("off")
        plt.tight_layout(pad=0)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption(f"2. Forgery Prob (max={max_conf:.2f})")

    col_idx = 2
    if show_sim:
        with cols[col_idx]:
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(sim_map, cmap="viridis", vmin=0, vmax=1)
            ax.axis("off")
            plt.tight_layout(pad=0)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.caption(f"3. Patch Self-Sim (max={max_sim:.2f})")
        col_idx += 1

    with cols[col_idx]:
        st.image(
            (binary_mask * 255).astype(np.uint8),
            caption=f"{col_idx + 1}. Binary Mask (th={threshold:.2f})",
            width="stretch",
        )
    col_idx += 1

    overlay_img = make_overlay(resized_rgb, binary_mask)
    with cols[col_idx]:
        st.image(
            overlay_img,
            caption=f"{col_idx + 1}. Forgery Overlay",
            width="stretch",
        )

    st.download_button(
        label="⬇️ Download Forgery Overlay (PNG)",
        data=numpy_to_png_bytes(overlay_img),
        file_name=f"overlay_{Path(source_label).stem}.png",
        mime="image/png",
    )