import os
from PIL import Image, ImageDraw, ImageFont

OUTPUT_PDF = "outputs/VizExperts_AI_Assignment.pdf"

image_entries = [
    ("Test Case 1: BG_00_TestImage.png (Missing Top-Right Washer & Hex Nut)", "outputs/result_TestImage1.png"),
    ("Test Case 2: BG_00_TestImage2.png (All Visible Parts Present)", "outputs/result_TestImage2.png"),
    ("Test Case 3: BG_00_TestImage3.png (All Visible Parts Present)", "outputs/result_TestImage3.png"),
]

# --- UPDATED FONT LOADER (macOS Monospace) ---
def get_font(size):
    for path in ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Courier.dfont"]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()

pages = []

# --- Page 1: Problem Statement 1 Visual Results ---
loaded = []
for title, path in image_entries:
    if os.path.exists(path):
        img = Image.open(path).convert("RGB")
        target_w = 1400
        scale = target_w / img.width
        img_resized = img.resize((target_w, int(img.height * scale)), Image.Resampling.LANCZOS)
        loaded.append((title, img_resized))

header_h = 70
pad = 30
total_h = pad + sum(im.height + header_h + pad for _, im in loaded)
page1 = Image.new("RGB", (1400 + 2 * pad, total_h), (255, 255, 255))
draw1 = ImageDraw.Draw(page1)

y_cursor = pad
for title, im in loaded:
    draw1.text((pad, y_cursor + 18), title, fill=(20, 20, 20), font=get_font(24))
    y_cursor += header_h
    page1.paste(im, (pad, y_cursor))
    y_cursor += im.height + pad

pages.append(page1)

# --- Page 2: Problem Statement 2 High-Level Architecture ---
page2 = Image.new("RGB", (1460, 1650), (255, 255, 255))
draw2 = ImageDraw.Draw(page2)

ps2_text = """GITHUB REPOSITORY: https://github.com/YOUR_USERNAME/vizexperts-ai-assignment

PROBLEM STATEMENT 1 - APPROACH SUMMARY
- Mask Extraction & Occlusion Filtering: Loaded Mask_00_00.bmp (Red channel) with
  cv2.IMREAD_UNCHANGED and filtered out occluded parts (< 500 px) from 0000.json.
- Domain-Invariant Verification: Used Meta's DINOv2 (facebook/dinov2-small) cosine
  similarity + dilated Canny edge retention (Real vs. CAD) to handle synthetic-to-real
  lighting/color gaps and deep shadows.

================================================================================================

PROBLEM STATEMENT 2 - HIGH-LEVEL ARCHITECTURE (LOCATION & DIMENSIONS)

  [Real Camera Frame] ---> (1) Camera Calibration (Intrinsics K: fx, fy, cx, cy)
                                  |
  [3D CAD Mesh] ---------> (2) 6DoF Pose Estimation (FoundationPose / SuperPoint + PnP)
                                  |
                                  v
                           (3) 3D-to-2D CAD Projection & Part Segmentation (SAM 2)
                                  |
                 +----------------+----------------+
                 |                                 |
                 v                                 v
  (4A) Location Verification        (4B) Dimensional Verification
   - Compute 2D Mask IoU & 3D         - Fuse RGB-D Depth (e.g., RealSense) or
     centroid offset (dx, dy, dz)       known fiducial scale marker (ArUco)
   - Compare rotational/positional    - Back-project segmented pixels to 3D point
     shift against CAD tolerances       cloud & run ICP against CAD mesh (mm)

KEY ENGINEERING DECISIONS:
1. Metric Scale Recovery: A single uncalibrated 2D photo cannot distinguish a small nearby
   part from a large distant one due to perspective projection. Real-world measurement (mm)
   requires calibrated camera intrinsics paired with an RGB-D depth sensor or a known-size
   ArUco reference marker.
2. 6DoF Pose Alignment: Instead of assuming a static camera tripod, estimate assembly
   rotation & translation (R, t) from the 3D CAD model and project part masks into the live
   camera view.
3. Location Tolerance Check: Segment physical parts using SAM 2 prompted by projected CAD
   boxes; measure Mask IoU and centroid displacement (dx, dy, dz in mm) to flag misaligned
   parts.
4. Dimensional Tolerance Check: Align the back-projected 3D point cloud of each part to its
   CAD mesh via Iterative Closest Point (ICP) and compute Chamfer surface deviation to catch
   wrong fastener grades, bent plates, or out-of-spec dimensions.
"""

draw2.multiline_text((50, 50), ps2_text, fill=(20, 20, 20), font=get_font(20), spacing=14)
pages.append(page2)

pages[0].save(
    OUTPUT_PDF,
    "PDF",
    resolution=100.0,
    save_all=True,
    append_images=pages[1:],
    quality=80,
    optimize=True,
)

size_kb = os.path.getsize(OUTPUT_PDF) / 1024
print(f"Created {OUTPUT_PDF} ({size_kb:.1f} KB)")