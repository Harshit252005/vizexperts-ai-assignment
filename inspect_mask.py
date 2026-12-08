import json
import cv2
import numpy as np

mask = cv2.imread("data/Mask_00_00.bmp", cv2.IMREAD_UNCHANGED)
with open("data/0000.json", "r") as f:
    part_map = json.load(f)["Mask_00_00.bmp"]

print("Mask shape:", mask.shape, "| dtype:", mask.dtype)

# Check which BGR channel holds the StencilValues
for i, ch_name in enumerate(["Blue (0)", "Green (1)", "Red (2)"]):
    vals = np.unique(mask[:, :, i])
    print(f"Channel {ch_name}: {vals}")

# Automatically pick the channel that has non-zero values
active_ch = max(range(3), key=lambda c: len(np.unique(mask[:, :, c])))
mask_2d = mask[:, :, active_ch]

print(f"\n--- Visible Parts in Channel {active_ch} ---")
for item in part_map:
    val = item["StencilValue"]
    pixel_count = int(np.sum(mask_2d == val))
    if pixel_count > 0:
        print(f"ID {val:2d} | {item['Name']:35s} | {pixel_count} pixels")