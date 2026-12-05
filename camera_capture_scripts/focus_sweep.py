#!/usr/bin/env python3
"""Sweep LensPosition on both cameras and measure how sharp a target is at each setting.

Run it twice, without moving the rig between runs:
    python3 focus_sweep.py near   # textured target at the CLOSEST distance THIMBLE must see well
    python3 focus_sweep.py far    # textured target / scene several metres away

Each run writes, in ~/Desktop/THIMBLE_Vision/focus/:
    focus_<label>.csv              sharpness per LensPosition, per camera
    focus_<label>_cam0.png, cam1   contact sheets of the centre crop at every position

Sharpness = variance of the Laplacian over the centre crop. Only compare numbers within
one camera and one run; they depend on the target and lighting.
"""
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from libcamera import controls
from picamera2 import Picamera2

SIZE = (2304, 1296)            # same sensor mode as capture_synced.py
FPS = 30.0
POSITIONS = [round(float(x), 2) for x in np.arange(0.0, 4.01, 0.25)]  # dioptres; 4.0 = 25 cm
ROI_FRAC = 0.25                # centre crop (fraction of width and height) put the target here
SETTLE_S = 0.6                 # time for the lens to move and a few new frames to arrive
WARMUP_S = 2.0
OUT = Path.home() / "Desktop" / "THIMBLE_Vision" / "focus"
CAM_IDXS = (0, 1)


def open_cam(idx: int) -> Picamera2:
    cam = Picamera2(idx)
    frame_us = int(round(1e6 / FPS))
    cfg = cam.create_video_configuration(
        main={"size": SIZE, "format": "RGB888"},
        sensor={"output_size": SIZE, "bit_depth": 10},
        buffer_count=4,
        controls={"FrameDurationLimits": (frame_us, frame_us),
                  "AfMode": controls.AfModeEnum.Manual,
                  "LensPosition": 0.0})
    cam.configure(cfg)
    cam.start()
    return cam


def lock_exposure(cam: Picamera2):
    """Freeze exposure/gain so brightness and noise don't change across the sweep."""
    md = cam.capture_metadata()
    cc = cam.camera_controls
    c = {"ExposureTime": int(md["ExposureTime"]), "AnalogueGain": float(md["AnalogueGain"])}
    if "ExposureTimeMode" in cc:
        c["ExposureTimeMode"] = 1
        if "AnalogueGainMode" in cc:
            c["AnalogueGainMode"] = 1
    elif "AeEnable" in cc:
        c["AeEnable"] = False
    cam.set_controls(c)


def centre_crop(img):
    h, w = img.shape[:2]
    rh, rw = int(h * ROI_FRAC), int(w * ROI_FRAC)
    return img[(h - rh) // 2:(h + rh) // 2, (w - rw) // 2:(w + rw) // 2]


def sharpness(roi) -> float:
    gray = cv2.cvtColor(np.ascontiguousarray(roi), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def contact_sheet(crops, path: Path, per_row: int = 4):
    tiles = []
    for p, s, roi in crops:
        t = cv2.resize(roi, (roi.shape[1] // 2, roi.shape[0] // 2), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"LP {p:.2f}  S {s:.0f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        tiles.append(t)
    while len(tiles) % per_row:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)]
    cv2.imwrite(str(path), np.vstack(rows))


def main() -> int:
    label = sys.argv[1] if len(sys.argv) > 1 else "target"
    OUT.mkdir(parents=True, exist_ok=True)
    cams = []
    results = {i: [] for i in CAM_IDXS}
    try:
        cams = [open_cam(i) for i in CAM_IDXS]
        time.sleep(WARMUP_S)
        for cam in cams:
            lock_exposure(cam)
        lp_max = min(float(c.camera_controls["LensPosition"][1]) for c in cams)
        positions = [p for p in POSITIONS if p <= lp_max]

        print(f"{'LP':>6} " + " ".join(f"{'cam' + str(i):>10}" for i in CAM_IDXS))
        for p in positions:
            for cam in cams:
                cam.set_controls({"LensPosition": p})
            time.sleep(SETTLE_S)
            line = f"{p:6.2f} "
            for i, cam in zip(CAM_IDXS, cams):
                req = cam.capture_request()
                try:
                    img = req.make_array("main")
                    reported = req.get_metadata().get("LensPosition")
                finally:
                    req.release()
                roi = centre_crop(img).copy()
                s = sharpness(roi)
                results[i].append((p, s, roi, reported))
                line += f"{s:10.1f} "
            print(line)
    except KeyboardInterrupt:
        print("\nStopped by user.", file=sys.stderr)
    finally:
        for cam in cams:
            try:
                cam.stop()
            finally:
                cam.close()

    if not any(results.values()):
        return 1

    csv_path = OUT / f"focus_{label}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lens_position"] + [f"cam{i}_{k}" for i in CAM_IDXS for k in ("sharpness", "reported_lp")])
        for row in zip(*(results[i] for i in CAM_IDXS)):
            w.writerow([row[0][0]] + [v for r in row for v in (round(r[1], 2), r[3])])

    print(f"\nRun '{label}':")
    for i in CAM_IDXS:
        rs = results[i]
        contact_sheet([(p, s, roi) for p, s, roi, _ in rs], OUT / f"focus_{label}_cam{i}.png")
        peak = max(s for _, s, _, _ in rs)
        best = max(rs, key=lambda r: r[1])[0]
        good = [p for p, s, _, _ in rs if s >= 0.9 * peak]
        print(f"  cam{i}: sharpest at LP {best:.2f}; within 90% of peak for LP "
              f"{min(good):.2f}-{max(good):.2f}")
    print(f"Saved {csv_path} and contact sheets in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
