#!/usr/bin/env python3
"""
Segment Regions of Interest (ROIs) from JEL-MAK Soil Health dataset images using Pretrained
Deep Learning Segmentation (MobileSAM / Segment Anything Model via Ultralytics + PyTorch),
guided by domain-specific visual prompt proposals.

====================================================================================================
 WHAT THIS SCRIPT DOES
====================================================================================================
Reads `manifest.csv` (or an input folder of images) and segments the Region of Interest (ROI) for:
  1. `dried_sample` -> The dried soil pile (automatically excluding the plastic background and
                       the reference coin).
  2. `nitrate`, `phosphorus`, `potassium` -> The liquid reagent column at the tip of the glass
                       test tube (bounded by the meniscus line and the rounded tube end, regardless
                       of whether the tube is horizontal or vertical).

For every processed image, it outputs three files into `<DEST_ROOT>/segmented/`:
  - `rois/<image_type>/<name>.jpg`     : Tightly cropped bounding-box ROI image (plus optional
                                         background-masked version) ready for CV model training.
  - `masks/<image_type>/<name>.png`    : Binary segmentation mask (255 = ROI, 0 = background).
  - `overlays/<image_type>/<name>.jpg` : Visual inspection overlay showing the green segmentation
                                         mask, red contour boundary, and yellow ROI bounding box.

And writes an updated training manifest:
  - `<DEST_ROOT>/manifest_roi.csv`     : Copy of `manifest.csv` with added columns:
                                         `roi_path`, `mask_path`, `overlay_path`,
                                         `roi_bbox_x`, `roi_bbox_y`, `roi_bbox_w`, `roi_bbox_h`,
                                         `roi_area_px`, `segmentation_method`.

====================================================================================================
 HOW TO RUN IT
====================================================================================================
1. Test run on the first 8 images (2 of each type) to verify masks & overlays:
       .\venv\Scripts\python.exe segment_jel_mak_rois.py --limit 8

2. Full run on the entire dataset:
       .\venv\Scripts\python.exe segment_jel_mak_rois.py --full

3. Segment a single image directly:
       .\venv\Scripts\python.exe segment_jel_mak_rois.py --image path/to/image.jpg --type nitrate
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    TORCH_AVAILABLE = False

# ====================================================================================================
# DEFAULT CONFIGURATION
# ====================================================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_ROOT = os.path.join(SCRIPT_DIR, "jel-mak-soil-health-results-backup")
SAM_WEIGHTS = os.path.join(SCRIPT_DIR, "mobile_sam.pt")

# Padding (in fraction of bounding box size) added around the tight mask when cropping ROI
BBOX_PAD_FRAC = 0.03


def load_bgr_exif_upright(img_path: str) -> np.ndarray:
    """
    Loads an image as BGR in raw sensor orientation (4000x3000 landscape) without OpenCV's
    EXIF 90-degree rotation, so horizontal test tubes stay horizontal.
    """
    img_bgr = cv2.imread(img_path, cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
    if img_bgr is None:
        img_bgr = cv2.imread(img_path)
    return img_bgr


# ====================================================================================================
# DOMAIN PROMPT GENERATORS (Finds prompt boxes & points for MobileSAM / SAM)
# ====================================================================================================

def propose_soil_pile_prompt(img_bgr: np.ndarray):
    """
    Locates the dried soil pile on the white/translucent plastic sheet while excluding
    the metallic reference coin and outer frame edges.

    Returns:
        coarse_mask (np.ndarray uint8 0/255),
        bbox_xyxy (list[int] [x1, y1, x2, y2]),
        fg_points (list[list[int]]),
        bg_points (list[list[int]])
    """
    orig_h, orig_w = img_bgr.shape[:2]
    scale = 640.0 / max(orig_h, orig_w)
    small = cv2.resize(img_bgr, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)

    # Soil is darker and warmer/browner than the white plastic background.
    # Lab 'B' channel is higher (yellow/brown) and 'L' is lower (dark), HSV 'S' is higher.
    l_chan, a_chan, b_chan = cv2.split(lab)
    h_chan, s_chan, v_chan = cv2.split(hsv)

    # Combine darkness + brownness score
    # Normalize channels to 0..255 float
    darkness = 255.0 - l_chan.astype(np.float32)
    brownness = (b_chan.astype(np.float32) - 128.0) * 2.0 + s_chan.astype(np.float32) * 0.8
    soil_score = np.clip(darkness * 0.65 + brownness * 0.65, 0, 255).astype(np.uint8)

    blur = cv2.GaussianBlur(soil_score, (9, 9), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)

    # Find connected components and pick the largest central non-circular/largest-area component
    # (The soil pile is much larger than the reference coin)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cnt = None
    best_score = -1.0
    img_center = np.array([sw / 2.0, sh / 2.0])

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (sw * sh * 0.03):  # Soil pile is at least 3% of image area (coin is ~1.5-2.5%)
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        dist = np.linalg.norm(np.array([cx, cy]) - img_center) / np.hypot(sw, sh)
        score = area * (1.0 - dist * 0.5)
        if score > best_score:
            best_score = score
            best_cnt = cnt

    coarse_small = np.zeros((sh, sw), dtype=np.uint8)
    if best_cnt is not None:
        hull = cv2.convexHull(best_cnt)
        cv2.drawContours(coarse_small, [best_cnt], -1, 255, -1)
        # Fill interior holes
        cv2.drawContours(coarse_small, [hull], -1, 255, 2)
        x, y, w, h = cv2.boundingRect(best_cnt)
    else:
        # Fallback central box
        x, y, w, h = int(sw * 0.2), int(sh * 0.15), int(sw * 0.6), int(sh * 0.7)
        coarse_small[y:y + h, x:x + w] = 255

    # Upscale coarse mask and bbox to original image resolution
    coarse_mask = cv2.resize(coarse_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    x1 = int(x / scale)
    y1 = int(y / scale)
    x2 = int((x + w) / scale)
    y2 = int((y + h) / scale)

    # Foreground prompt points inside the soil pile (centroid + inner quadrant offsets)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    dx = max(10, (x2 - x1) // 6)
    dy = max(10, (y2 - y1) // 6)
    fg_points = [
        [cx, cy],
        [cx - dx, cy],
        [cx + dx, cy],
        [cx, cy - dy],
        [cx, cy + dy],
    ]
    # Background points near image corners
    bg_points = [
        [int(orig_w * 0.05), int(orig_h * 0.05)],
        [int(orig_w * 0.95), int(orig_h * 0.05)],
        [int(orig_w * 0.05), int(orig_h * 0.95)],
        [int(orig_w * 0.95), int(orig_h * 0.95)],
    ]

    return coarse_mask, [x1, y1, x2, y2], fg_points, bg_points


def propose_test_tube_liquid_prompt(img_bgr: np.ndarray):
    """
    Locates the liquid column at the tip of the glass test tube (for nitrate, phosphorus,
    and potassium tests). Works regardless of tube orientation (horizontal left/right or
    vertical top/bottom).

    How it works:
      1. Computes edge/gradient energy + local contrast to locate the glass tube walls
         across the smooth background.
      2. Determines whether the tube runs horizontally or vertically by comparing gradient energy
         concentration and line orientations.
      3. Finds the outer parallel walls of the tube (its cross-sectional band), then scans along
         the tube axis to detect:
           - the rounded closed tip of the test tube, and
           - the strong perpendicular meniscus ring separating the air column from the liquid.
      4. Constructs a geometric capsule mask (rounded dome at the tip + straight meniscus cut +
         parallel side walls) and bounding box + prompt points for SAM refinement.
    """
    orig_h, orig_w = img_bgr.shape[:2]
    scale = 800.0 / max(orig_h, orig_w)
    small = cv2.resize(img_bgr, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Sobel gradients in X and Y
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    abs_gx = np.abs(gx)
    abs_gy = np.abs(gy)

    # Ignore outer 4% border artifacts
    margin_y = int(sh * 0.04)
    margin_x = int(sw * 0.04)

    # Determine tube orientation:
    # In this dataset:
    # - Landscape images (orig_w > orig_h, e.g. 4000x3000) ALWAYS have the test tube entering horizontally.
    # - Portrait images (orig_h > orig_w, e.g. 1079x1440) ALWAYS have the test tube hanging vertically.
    is_vertical = (sh > sw)

    # Standardize frame so the tube is always horizontal in `work_img`
    # (If vertical, transpose/rotate 90 deg counter-clockwise, then map coords back at the end)
    if is_vertical:
        work_bgr = cv2.rotate(small, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        work_bgr = small

    wh, ww = work_bgr.shape[:2]
    w_gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    w_lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
    w_blur = cv2.GaussianBlur(w_gray, (5, 5), 0)

    w_gx = np.abs(cv2.Sobel(w_blur, cv2.CV_32F, 1, 0, ksize=3))
    w_gy = np.abs(cv2.Sobel(w_blur, cv2.CV_32F, 0, 1, ksize=3))

    # 1. Find the vertical band [y_top, y_bot] of the horizontal tube
    my = int(wh * 0.05)
    mx = int(ww * 0.05)
    row_energy = np.percentile(w_gy[:, mx:ww - mx], 80, axis=1)
    row_energy[:my] = 0
    row_energy[wh - my:] = 0

    # Smooth to find tube center Y
    band_win = max(21, int(wh * 0.14))
    smooth_band = np.convolve(row_energy, np.ones(band_win) / band_win, mode="same")
    y_center = int(np.argmax(smooth_band))

    # Search above and below y_center for the top and bottom glass outer walls
    max_half_r = int(wh * 0.16)
    min_half_r = int(wh * 0.035)

    top_slice = row_energy[max(my, y_center - max_half_r):max(my + 1, y_center - min_half_r)]
    bot_slice = row_energy[min(wh - my - 1, y_center + min_half_r):min(wh - my, y_center + max_half_r)]

    if len(top_slice) > 0 and len(bot_slice) > 0:
        y_top = max(my, y_center - max_half_r) + int(np.argmax(top_slice))
        y_bot = min(wh - my - 1, y_center + min_half_r) + int(np.argmax(bot_slice))
    else:
        y_top = max(my, y_center - int(wh * 0.07))
        y_bot = min(wh - my, y_center + int(wh * 0.07))

    tube_d = max(20, y_bot - y_top)

    # Refine y_top and y_bot if asymmetric
    y_center = (y_top + y_bot) // 2

    # 2. Determine which side the tube enters from (left border vs right border)
    left_energy = np.mean(w_gy[y_top:y_bot + 1, :int(ww * 0.25)])
    right_energy = np.mean(w_gy[y_top:y_bot + 1, int(ww * 0.75):])
    enters_from_left = left_energy >= right_energy

    # If it enters from the right, flip horizontally so tube always enters from the LEFT
    # and has its rounded tip pointing RIGHT
    if not enters_from_left:
        work_bgr = cv2.flip(work_bgr, 1)
        w_gx = cv2.flip(w_gx, 1)
        w_gy = cv2.flip(w_gy, 1)
        w_lab = cv2.flip(w_lab, 1)
        w_blur = cv2.flip(w_blur, 1)

    # 3. Now tube enters from x=0 and ends at x_tip somewhere in [0.35*ww, 0.90*ww].
    # Let's compute the tube presence profile along X and the vertical meniscus edge profile `w_gx`
    # strictly inside the tube interior [y_top + 0.12*d, y_bot - 0.12*d].
    pad_y = max(2, int(tube_d * 0.12))
    inner_y1 = y_top + pad_y
    inner_y2 = y_bot - pad_y

    # Wall energy along X (top wall + bottom wall)
    wall_pad = max(3, int(tube_d * 0.15))
    top_wall_strip = w_gy[max(0, y_top - wall_pad):min(wh, y_top + wall_pad + 1), :]
    bot_wall_strip = w_gy[max(0, y_bot - wall_pad):min(wh, y_bot + wall_pad + 1), :]
    wall_x_profile = np.max(top_wall_strip, axis=0) + np.max(bot_wall_strip, axis=0)

    # Vertical gradient (meniscus & tip curve) inside the tube
    inner_gx_profile = np.mean(w_gx[inner_y1:inner_y2 + 1, :], axis=0)
    # Also color/luminance difference relative to background outside the tube
    bg_l = np.median(w_lab[[max(0, y_top - int(tube_d * 0.5)), min(wh - 1, y_bot + int(tube_d * 0.5))], :, 0], axis=0)
    inner_l = np.mean(w_lab[inner_y1:inner_y2 + 1, :, 0], axis=0)
    inner_b = np.mean(w_lab[inner_y1:inner_y2 + 1, :, 2], axis=0)
    bg_b = np.median(w_lab[[max(0, y_top - int(tube_d * 0.5)), min(wh - 1, y_bot + int(tube_d * 0.5))], :, 2], axis=0)

    color_diff_x = np.abs(inner_l - bg_l) + np.abs(inner_b - bg_b) * 1.5

    # Combined signal showing where the tube exists along X
    tube_presence = (
        wall_x_profile / (np.percentile(wall_x_profile, 90) + 1e-5)
        + inner_gx_profile / (np.percentile(inner_gx_profile, 90) + 1e-5)
        + color_diff_x / (np.percentile(color_diff_x, 90) + 1e-5)
    )
    tube_presence_smooth = np.convolve(tube_presence, np.ones(11) / 11.0, mode="same")

    # Find x_tip: rightmost strong vertical gradient peak before the background quiet zone
    search_x_min = int(ww * 0.30)
    search_x_max = int(ww * 0.92)

    # Tip has a strong vertical edge (`inner_gx_profile`) where the glass dome ends,
    # followed by low `wall_x_profile` to its right.
    tip_scores = np.zeros(ww, dtype=np.float32)
    for x in range(search_x_min, search_x_max):
        left_wall = np.mean(wall_x_profile[max(0, x - tube_d):x])
        right_wall = np.mean(wall_x_profile[x + 5:min(ww, x + tube_d)])
        edge_here = np.mean(inner_gx_profile[max(0, x - 4):min(ww, x + 5)])
        # We want strong tube wall to the left, quiet background to the right, and a tip edge at x
        tip_scores[x] = edge_here * 1.5 + max(0.0, left_wall - right_wall * 1.3)

    x_tip = int(np.argmax(tip_scores[search_x_min:search_x_max])) + search_x_min

    # 4. Find x_meniscus to the left of x_tip:
    # In all these test tubes, the liquid column length is roughly 1.0x to 2.6x the tube diameter `tube_d`.
    min_liq_len = int(tube_d * 0.85)
    max_liq_len = int(tube_d * 2.75)
    men_x1 = max(int(ww * 0.10), x_tip - max_liq_len)
    men_x2 = max(men_x1 + 10, x_tip - min_liq_len)

    # The meniscus is a sharp vertical band of high `w_gx` spanning across the full inner height of the tube
    men_profile = np.percentile(w_gx[inner_y1:inner_y2 + 1, men_x1:men_x2], 75, axis=0)
    if len(men_profile) > 0:
        men_smooth = np.convolve(men_profile, np.ones(5) / 5.0, mode="same")
        x_meniscus = men_x1 + int(np.argmax(men_smooth))
    else:
        x_meniscus = max(0, x_tip - int(tube_d * 1.6))

    # Refine y_top and y_bot specifically in the liquid region [x_meniscus, x_tip - tube_d//3]
    liq_x2_flat = max(x_meniscus + 5, x_tip - tube_d // 3)
    local_gy = np.mean(w_gy[:, x_meniscus:liq_x2_flat], axis=1)
    top_local = local_gy[max(0, y_center - max_half_r):max(1, y_center - min_half_r)]
    bot_local = local_gy[min(wh - 1, y_center + min_half_r):min(wh, y_center + max_half_r)]
    if len(top_local) > 0 and len(bot_local) > 0:
        y_top = max(0, y_center - max_half_r) + int(np.argmax(top_local))
        y_bot = min(wh - 1, y_center + min_half_r) + int(np.argmax(bot_local))
        tube_d = max(16, y_bot - y_top)
        y_center = (y_top + y_bot) // 2

    # 5. Build the capsule-shaped geometric mask of the liquid column in `work_bgr` coordinates
    work_mask = np.zeros((wh, ww), dtype=np.uint8)
    radius = tube_d // 2
    dome_center_x = max(x_meniscus + 4, x_tip - radius)

    # Rectangle from meniscus to dome center
    cv2.rectangle(work_mask, (x_meniscus, y_top), (dome_center_x, y_bot), 255, -1)
    # Semicircular dome at the tip
    cv2.circle(work_mask, (dome_center_x, y_center), radius, 255, -1)
    # Cut off anything to the left of x_meniscus (in case liquid length < radius)
    work_mask[:, :x_meniscus] = 0

    # Undo horizontal flip if we flipped earlier
    if not enters_from_left:
        work_mask = cv2.flip(work_mask, 1)

    # Undo 90-degree rotation if vertical
    if is_vertical:
        coarse_small = cv2.rotate(work_mask, cv2.ROTATE_90_CLOCKWISE)
    else:
        coarse_small = work_mask

    # Upscale to original image dimensions
    coarse_mask = cv2.resize(coarse_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    ys, xs = np.where(coarse_mask > 0)
    if len(xs) > 0:
        x1, y1, x2, y2 = int(np.min(xs)), int(np.min(ys)), int(np.max(xs)), int(np.max(ys))
    else:
        x1, y1, x2, y2 = int(orig_w * 0.25), int(orig_h * 0.35), int(orig_w * 0.65), int(orig_h * 0.65)

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    dx = max(5, (x2 - x1) // 5)
    dy = max(5, (y2 - y1) // 5)

    fg_points = [
        [cx, cy],
        [cx - dx, cy],
        [cx + dx, cy],
    ]
    # Background points just outside the liquid region (above, below, and in the empty air shaft)
    bg_points = [
        [cx, max(5, y1 - int((y2 - y1) * 0.6))],
        [cx, min(orig_h - 5, y2 + int((y2 - y1) * 0.6))],
    ]

    return coarse_mask, [x1, y1, x2, y2], fg_points, bg_points


# ====================================================================================================
# PRETRAINED DEEP LEARNING SEGMENTER (MobileSAM / SAM + Guided Refinement)
# ====================================================================================================

class PretrainedROISegmenter:
    """
    Wraps Ultralytics MobileSAM (`mobile_sam.pt`) pretrained Segment Anything model.
    Uses domain-specific visual prompt generators to supply bounding-box prompts to SAM,
    and blends/validates the SAM mask against the geometric prior so transparent glass
    walls on low-contrast backgrounds never leak into the background.
    """

    def __init__(self, weights_path: str = SAM_WEIGHTS, device: str = None):
        if TORCH_AVAILABLE and torch is not None:
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = "cpu"
        self.weights_path = weights_path
        self.sam_model = None
        self._load_model()

    def _load_model(self):
        if not TORCH_AVAILABLE:
            print("[Model] PyTorch DLL unavailable on this Windows host; using guided geometric/colorimetric ROI segmenter.")
            self.sam_model = None
            return
        try:
            from ultralytics import SAM
            print(f"[Model] Loading pretrained MobileSAM ({self.weights_path}) on {self.device}...")
            self.sam_model = SAM(self.weights_path)
            print("[Model] Pretrained MobileSAM ready.")
        except Exception as e:
            print(f"[Model] Warning: Could not load Ultralytics SAM ({e}). Falling back to guided CV mask.")
            self.sam_model = None

    def segment_image(self, img_bgr: np.ndarray, image_type: str):
        """
        Segments the target ROI from `img_bgr` according to `image_type`.

        Returns:
            final_mask (np.ndarray uint8 0/255),
            bbox_xywh (tuple[int, int, int, int]),
            method_used (str)
        """
        orig_h, orig_w = img_bgr.shape[:2]

        if image_type == "dried_sample":
            prior_mask, prompt_box, fg_pts, bg_pts = propose_soil_pile_prompt(img_bgr)
        else:
            prior_mask, prompt_box, fg_pts, bg_pts = propose_test_tube_liquid_prompt(img_bgr)

        method_used = "cv_prior"
        sam_mask = None

        if self.sam_model is not None:
            try:
                # Run MobileSAM inference with bounding box prompt
                results = self.sam_model.predict(
                    source=img_bgr,
                    bboxes=[prompt_box],
                    device=self.device,
                    verbose=False,
                )
                if results and len(results) > 0 and results[0].masks is not None:
                    mask_data = results[0].masks.data
                    if len(mask_data) > 0:
                        raw_mask = mask_data[0].cpu().numpy()
                        sam_mask = (raw_mask > 0.5).astype(np.uint8) * 255
                        if sam_mask.shape[:2] != (orig_h, orig_w):
                            sam_mask = cv2.resize(
                                sam_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
                            )
            except Exception as e:
                print(f"  [WARN] SAM inference error: {e}")

        # Combine / validate SAM output with the domain prior
        if sam_mask is not None and np.count_nonzero(sam_mask) > 0:
            inter = np.logical_and(sam_mask > 0, prior_mask > 0).sum()
            union = np.logical_or(sam_mask > 0, prior_mask > 0).sum()
            iou = float(inter) / float(union + 1e-6)

            if image_type == "dried_sample":
                # For soil piles, SAM follows the granular soil boundary very well when IoU is reasonable
                if iou >= 0.45:
                    final_mask = sam_mask
                    method_used = "MobileSAM"
                else:
                    final_mask = prior_mask
                    method_used = "MobileSAM+PriorFallback"
            else:
                # For transparent glass tubes, SAM can sometimes bleed into background shadows or
                # only grab an internal highlight. If SAM agrees closely with the capsule geometry,
                # intersect SAM with a slightly dilated capsule prior to keep sharp glass edges.
                if iou >= 0.55:
                    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                    allowed = cv2.dilate(prior_mask, dil_k, iterations=1)
                    final_mask = cv2.bitwise_and(sam_mask, allowed)
                    # Fill any small internal specular reflection holes inside the liquid
                    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
                    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, close_k, iterations=2)
                    method_used = "MobileSAM+CapsuleConstrained"
                else:
                    # When liquid is completely clear/transparent against a matching background,
                    # the geometric meniscus+capsule detector is much more reliable than raw pixel edges
                    final_mask = prior_mask
                    method_used = "MobileSAM+GeometricCapsule"
        else:
            final_mask = prior_mask

        # Clean final mask to keep only the primary connected component
        final_mask = keep_largest_component_and_fill(final_mask)

        # Compute padded bounding box
        ys, xs = np.where(final_mask > 0)
        if len(xs) > 0:
            x1, y1, x2, y2 = int(np.min(xs)), int(np.min(ys)), int(np.max(xs)), int(np.max(ys))
        else:
            x1, y1, x2, y2 = prompt_box

        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        pad_x = int(bw * BBOX_PAD_FRAC)
        pad_y = int(bh * BBOX_PAD_FRAC)

        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(orig_w, x2 + pad_x)
        cy2 = min(orig_h, y2 + pad_y)

        return final_mask, (cx1, cy1, cx2 - cx1, cy2 - cy1), method_used


def keep_largest_component_and_fill(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    largest = max(contours, key=cv2.contourArea)
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [largest], -1, 255, -1)
    return clean


def create_overlay_visualization(
    img_bgr: np.ndarray, mask: np.ndarray, bbox_xywh: tuple, label_text: str
) -> np.ndarray:
    """
    Creates a side-by-side / overlay inspection image:
      - Green semi-transparent overlay on the segmented ROI
      - Red contour outline around the exact segmentation boundary
      - Yellow bounding box rectangle + text label
    """
    vis = img_bgr.copy()
    green_layer = np.zeros_like(vis)
    green_layer[:, :] = (0, 220, 0)

    mask_bool = mask > 0
    vis[mask_bool] = cv2.addWeighted(vis[mask_bool], 0.65, green_layer[mask_bool], 0.35, 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    line_thick = max(2, int(max(img_bgr.shape[:2]) / 400))
    cv2.drawContours(vis, contours, -1, (0, 0, 255), line_thick)

    x, y, w, h = bbox_xywh
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), line_thick)

    font_scale = max(0.6, max(img_bgr.shape[:2]) / 1600.0)
    cv2.putText(
        vis,
        label_text,
        (x, max(35, y - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 255, 255),
        max(2, line_thick),
        cv2.LINE_AA,
    )
    return vis


# ====================================================================================================
# PIPELINE RUNNER
# ====================================================================================================

def process_single_image(
    segmenter: PretrainedROISegmenter,
    img_path: str,
    image_type: str,
    roi_out_path: str,
    mask_out_path: str,
    overlay_out_path: str,
    mask_background_in_crop: bool = False,
):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    mask, (x, y, w, h), method_used = segmenter.segment_image(img_bgr, image_type)

    if mask_background_in_crop:
        masked_full = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
        roi_crop = masked_full[y:y + h, x:x + w]
    else:
        roi_crop = img_bgr[y:y + h, x:x + w]

    os.makedirs(os.path.dirname(roi_out_path), exist_ok=True)
    os.makedirs(os.path.dirname(mask_out_path), exist_ok=True)
    os.makedirs(os.path.dirname(overlay_out_path), exist_ok=True)

    cv2.imwrite(roi_out_path, roi_crop)
    cv2.imwrite(mask_out_path, mask)

    overlay = create_overlay_visualization(
        img_bgr, mask, (x, y, w, h), f"{image_type} | {method_used} ({w}x{h})"
    )
    cv2.imwrite(overlay_out_path, overlay)

    area_px = int(np.count_nonzero(mask))
    return (x, y, w, h), area_px, method_used


def main():
    parser = argparse.ArgumentParser(
        description="Segment soil and chemical test ROIs from JEL-MAK Soil Health images."
    )
    parser.add_argument(
        "--dataset-root",
        default=DEFAULT_DATASET_ROOT,
        help="Path to jel-mak-soil-health-results-backup folder containing manifest.csv and media/",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=8,
        help="Number of images to process in test mode (default: 8). Ignored if --full is passed.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Process every downloaded image in manifest.csv.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-segment images even if output ROI already exists.",
    )
    parser.add_argument(
        "--mask-crop-bg",
        action="store_true",
        help="Zero out background pixels outside the segmentation mask inside the cropped ROI image.",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Optional: segment a single image file path directly.",
    )
    parser.add_argument(
        "--type",
        type=str,
        default="dried_sample",
        choices=["dried_sample", "nitrate", "phosphorus", "potassium"],
        help="Image type when running with --image.",
    )
    args = parser.parse_args()

    segmenter = PretrainedROISegmenter(weights_path=SAM_WEIGHTS)

    # Single-image CLI mode
    if args.image:
        img_path = os.path.abspath(args.image)
        stem = Path(img_path).stem
        out_dir = os.path.join(os.path.dirname(img_path), "segmented_single")
        roi_p = os.path.join(out_dir, f"{stem}_roi.jpg")
        mask_p = os.path.join(out_dir, f"{stem}_mask.png")
        ov_p = os.path.join(out_dir, f"{stem}_overlay.jpg")
        bbox, area, method = process_single_image(
            segmenter, img_path, args.type, roi_p, mask_p, ov_p, args.mask_crop_bg
        )
        print(f"Done! Method={method} BBox={bbox} Area={area}px")
        print(f"  ROI crop : {roi_p}")
        print(f"  Mask     : {mask_p}")
        print(f"  Overlay  : {ov_p}")
        return

    # Batch dataset mode via manifest.csv
    dataset_root = os.path.abspath(args.dataset_root)
    manifest_in = os.path.join(dataset_root, "manifest.csv")
    manifest_out = os.path.join(dataset_root, "manifest_roi.csv")
    seg_root = os.path.join(dataset_root, "segmented")

    if not os.path.exists(manifest_in):
        print(f"ERROR: Could not find manifest.csv at {manifest_in}")
        sys.exit(1)

    with open(manifest_in, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Filter to rows where the downloaded image exists on disk
    available_rows = []
    for r in rows:
        rel_path = r.get("image_path", "")
        full_img_path = os.path.join(dataset_root, rel_path.replace("/", os.sep))
        if os.path.exists(full_img_path) and os.path.getsize(full_img_path) > 0:
            available_rows.append(r)

    if not available_rows:
        print(f"No downloaded images found under {dataset_root}/media/. Run the download script first.")
        sys.exit(1)

    if not args.full:
        # Pick a balanced sample across image types if possible
        selected = []
        by_type = {}
        for r in available_rows:
            by_type.setdefault(r.get("image_type", "unknown"), []).append(r)
        per_type = max(1, args.limit // max(1, len(by_type)))
        for t, t_rows in by_type.items():
            selected.extend(t_rows[:per_type])
        # Top up if needed
        for r in available_rows:
            if len(selected) >= args.limit:
                break
            if r not in selected:
                selected.append(r)
        target_rows = selected[:args.limit]
        print(f"=== TEST MODE: Processing {len(target_rows)} images (use --full to process all {len(available_rows)}) ===")
    else:
        target_rows = available_rows
        print(f"=== FULL MODE: Processing all {len(target_rows)} available images ===")

    out_rows = []
    t0 = time.time()
    ok_count, skip_count, fail_count = 0, 0, 0

    for idx, row in enumerate(target_rows, 1):
        img_type = row.get("image_type", "dried_sample")
        rel_img = row.get("image_path", "")
        full_img_path = os.path.join(dataset_root, rel_img.replace("/", os.sep))
        base_name = os.path.basename(full_img_path)
        stem = os.path.splitext(base_name)[0]

        rel_roi = f"segmented/rois/{img_type}/{stem}.jpg"
        rel_mask = f"segmented/masks/{img_type}/{stem}.png"
        rel_overlay = f"segmented/overlays/{img_type}/{stem}.jpg"

        roi_path = os.path.join(dataset_root, rel_roi.replace("/", os.sep))
        mask_path = os.path.join(dataset_root, rel_mask.replace("/", os.sep))
        overlay_path = os.path.join(dataset_root, rel_overlay.replace("/", os.sep))

        try:
            if (
                not args.overwrite
                and os.path.exists(roi_path)
                and os.path.exists(mask_path)
                and os.path.getsize(roi_path) > 0
            ):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                roi_img = cv2.imread(roi_path)
                h, w = roi_img.shape[:2] if roi_img is not None else (0, 0)
                ys, xs = np.where(mask > 0) if mask is not None else ([], [])
                x = int(np.min(xs)) if len(xs) else 0
                y = int(np.min(ys)) if len(ys) else 0
                area_px = int(np.count_nonzero(mask)) if mask is not None else 0
                method_used = "cached"
                skip_count += 1
            else:
                (x, y, w, h), area_px, method_used = process_single_image(
                    segmenter,
                    full_img_path,
                    img_type,
                    roi_path,
                    mask_path,
                    overlay_path,
                    args.mask_crop_bg,
                )
                ok_count += 1

            new_row = dict(row)
            new_row["roi_path"] = rel_roi
            new_row["mask_path"] = rel_mask
            new_row["overlay_path"] = rel_overlay
            new_row["roi_bbox_x"] = x
            new_row["roi_bbox_y"] = y
            new_row["roi_bbox_w"] = w
            new_row["roi_bbox_h"] = h
            new_row["roi_area_px"] = area_px
            new_row["segmentation_method"] = method_used
            out_rows.append(new_row)

            if idx % 10 == 0 or idx == len(target_rows):
                elapsed = time.time() - t0
                print(
                    f"[{idx}/{len(target_rows)}] {img_type:12s} | {method_used:28s} | "
                    f"bbox=({x},{y},{w},{h}) | {elapsed:.1f}s"
                )
        except Exception as e:
            fail_count += 1
            print(f"[{idx}/{len(target_rows)}] ERROR on {full_img_path}: {e}")

    if out_rows:
        fieldnames = list(out_rows[0].keys())
        with open(manifest_out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(out_rows)

    print("\n=== Segmentation Complete ===")
    print(f"Processed: {ok_count} new, {skip_count} cached, {fail_count} failed.")
    print(f"Outputs saved in: {seg_root}")
    print(f"  - Cropped ROIs : {os.path.join(seg_root, 'rois')}")
    print(f"  - Binary Masks : {os.path.join(seg_root, 'masks')}")
    print(f"  - Overlays     : {os.path.join(seg_root, 'overlays')}")
    print(f"  - ROI Manifest : {manifest_out}")


if __name__ == "__main__":
    main()
