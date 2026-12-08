import json
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

# --- Configuration ---
MASK_PATH = "data/Mask_00_00.bmp"
JSON_PATH = "data/0000.json"
CAD_PATH = "data/FG_00.png"

# Runs all 3 test images in one pass and saves separate visual outputs
TEST_IMAGES = [
    ("data/BG_00_TestImage.png", "outputs/result_TestImage1.png"),
    ("data/BG_00_TestImage2.png", "outputs/result_TestImage2.png"),
    ("data/BG_00_TestImage3.png", "outputs/result_TestImage3.png"),
]

MIN_PIXELS = 500          # Filter out tiny occluded background slivers
DINO_MIN_SIM = 0.25       # Minimum structural similarity for standard parts
EDGE_RETENTION_MIN = 0.25 # Real part must retain at least 25% of CAD's edge density
DINO_HIGH_CONF = 0.65     # High DINOv2 confidence threshold for shadowed parts

# 1. Load DINOv2 once (runs locally on Apple Silicon MPS or CPU)
print("Loading DINOv2 model...")
device = "mps" if torch.backends.mps.is_available() else "cpu"
processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
model = AutoModel.from_pretrained("facebook/dinov2-small").to(device)
model.eval()


def get_dino_embedding(bgr_crop):
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state[:, 0, :]


def compute_edge_retention(cad_bgr, real_bgr, binary_mask):
    # Dilate mask by 5px so the outer perimeter edge of washers/nuts is included
    kernel = np.ones((5, 5), np.uint8)
    dilated_mask = cv2.dilate(binary_mask.astype(np.uint8), kernel, iterations=2) > 0

    cad_gray = cv2.GaussianBlur(cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    real_gray = cv2.GaussianBlur(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)

    cad_edges = cv2.Canny(cad_gray, 40, 120)[dilated_mask]
    real_edges = cv2.Canny(real_gray, 40, 120)[dilated_mask]

    cad_density = float(np.mean(cad_edges > 0))
    real_density = float(np.mean(real_edges > 0))

    # If CAD itself is smooth (like the box plate), retention stays ~1.0
    if cad_density < 0.005:
        return 1.0
    return real_density / cad_density


# 2. Load shared mask, CAD render, and JSON mapping
mask_raw = cv2.imread(MASK_PATH, cv2.IMREAD_UNCHANGED)
mask_2d = mask_raw[:, :, 2]  # Red channel holds StencilValues
cad_img = cv2.imread(CAD_PATH)
H, W = mask_2d.shape

with open(JSON_PATH, "r") as f:
    json_data = json.load(f)
    part_map = json_data[list(json_data.keys())[0]]

# Precompute CAD embeddings and visible masks once
visible_parts = []
for item in part_map:
    val = item["StencilValue"]
    name = item["Name"]
    binary_mask = (mask_2d == val)
    if int(np.sum(binary_mask)) < MIN_PIXELS:
        continue

    ys, xs = np.where(binary_mask)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    pad_x, pad_y = int((x2 - x1) * 0.25), int((y2 - y1) * 0.25)

    cx1, cx2 = max(0, x1 - pad_x), min(W, x2 + pad_x)
    cy1, cy2 = max(0, y1 - pad_y), min(H, y2 + pad_y)

    cad_emb = get_dino_embedding(cad_img[cy1:cy2, cx1:cx2])
    visible_parts.append({
        "id": val,
        "name": name,
        "mask": binary_mask,
        "crop_box": (cy1, cy2, cx1, cx2),
        "cad_emb": cad_emb,
    })

os.makedirs("outputs", exist_ok=True)

# 3. Run detection across all test images
for real_path, output_path in TEST_IMAGES:
    real_img = cv2.imread(real_path)
    if real_img is None:
        print(f"Skipping {real_path} (file not found)")
        continue

    cad_vis = cad_img.copy()
    real_vis = real_img.copy()
    absent_overlay = real_img.copy()

    print(f"\n=== Results for {real_path} ===")
    print(f"{'ID':<4} | {'Part Name':<38} | {'DINO':<6} | {'EdgeRet':<7} | {'Status'}")
    print("-" * 78)

    absent_names = []
    present_count = 0

    for part in visible_parts:
        cy1, cy2, cx1, cx2 = part["crop_box"]
        binary_mask = part["mask"]

        real_emb = get_dino_embedding(real_img[cy1:cy2, cx1:cx2])
        dino_sim = float(F.cosine_similarity(part["cad_emb"], real_emb).item())
        edge_ret = compute_edge_retention(cad_img, real_img, binary_mask)

        # Two-tier decision rule: high DINOv2 similarity overrides low edge contrast in dark shadows
        if dino_sim >= DINO_HIGH_CONF and edge_ret >= 0.05:
            is_present = True
        else:
            is_present = (dino_sim >= DINO_MIN_SIM) and (edge_ret >= EDGE_RETENTION_MIN)

        status = "PRESENT" if is_present else "ABSENT"
        color = (0, 220, 0) if is_present else (0, 0, 255)

        print(f"{part['id']:<4} | {part['name']:<38} | {dino_sim:.3f}  | {edge_ret:.3f}   | {status}")

        contours, _ = cv2.findContours(binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(cad_vis, contours, -1, color, 6)
        cv2.drawContours(real_vis, contours, -1, color, 6)

        if is_present:
            present_count += 1
        else:
            absent_names.append(part["name"])
            absent_overlay[binary_mask] = (0, 0, 255)

    # Blend semi-transparent red highlight onto missing parts
    real_vis = cv2.addWeighted(absent_overlay, 0.35, real_vis, 0.65, 0)

    # Draw full-width summary banner at the top of the Real image
    cv2.rectangle(real_vis, (40, 40), (W - 40, 240), (20, 20, 20), -1)
    cv2.putText(
        real_vis,
        f"PRESENT: {present_count} (Green)  |  ABSENT: {len(absent_names)} (Red)",
        (70, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (255, 255, 255),
        4,
    )
    missing_str = ", ".join(absent_names) if absent_names else "None (All visible parts present)"
    cv2.putText(
        real_vis,
        f"Missing: {missing_str}",
        (70, 195),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (110, 110, 255),
        3,
    )

    combined = np.hstack([cad_vis, real_vis])
    combined_small = cv2.resize(combined, (0, 0), fx=0.4, fy=0.4)
    cv2.imwrite(output_path, combined_small)
    print(f"Saved: {output_path}")