#!/usr/bin/env python3
"""One labelled sample: a stereo pair from the Pi cameras, then Kinect (v1, model 1473)
reference depth at each position. Every capture, including the stereo pair, waits for Enter.

Static scenes only: the Kinect captures happen after the stereo pair, on keypress.
The Kinect is not opened until the stereo pair is saved, so its IR projector can't
show up in the NoIR images.

Usage:
  python3 capture_sample_v2.py --out ~/data/scenes                 # left + right Kinect positions
  python3 capture_sample_v2.py --out ~/data/scenes --positions center
  python3 capture_sample_v2.py --out ~/data/scenes --no-check      # skip the stereo re-capture

Each run makes a new timestamped folder inside --out containing:
  image_left.png, image_right.png, capture_meta.json        stereo pair
  kinect_<pos>_depth_mm.png     uint16 depth in mm, Kinect IR-camera frame, 0 = no data
  kinect_<pos>_ir.png           8-bit IR image (projector speckle visible)
  kinect_<pos>_stats.npz        per-pixel std (mm) and fraction of frames that were valid
  image_left_check.png, ...     stereo re-capture for the bump check (unless --no-check)
  sample.json                   what was captured, when, and the bump-check result

The "Failed to set the LED of K4W or 1473 device" message printed when the Kinect opens
is expected on a 1473 and can be ignored.
"""
import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import cv2
import freenect
import numpy as np

from capture_pair_v1 import ROOT, capture_stereo

N_DEPTH_FRAMES = 30        # static scene -> average many frames to cut noise
WARMUP_FRAMES = 10         # discard frames right after the stream starts
MIN_VALID_FRACTION = 0.8   # keep a pixel only if it had depth in >= 80% of frames
# Bump-check thresholds. These are heuristics: tune them on a few known-good samples.
MAX_SHIFT_PX = 0.5
MAX_FRAC_CHANGED = 0.01
CHANGE_LEVEL = 25          # grey-level difference counted as "changed"


def kinect_read(kind: str):
    """kind = 'depth' (mm, uint16) or 'ir' (8-bit). Returns (array, timestamp)."""
    if kind == "depth":
        r = freenect.sync_get_depth(0, freenect.DEPTH_MM)
    else:
        r = freenect.sync_get_video(0, freenect.VIDEO_IR_8BIT)
    if r is None:  # the sync wrapper returns None when the device can't be read
        raise RuntimeError("Kinect read failed. Is it on its power adapter and plugged in?")
    return r


def capture_kinect(out_dir: Path, pos: str) -> dict:
    for _ in range(WARMUP_FRAMES):
        kinect_read("depth")

    frames, last_ts = [], None
    while len(frames) < N_DEPTH_FRAMES:
        depth, ts = kinect_read("depth")
        if ts != last_ts:  # don't count the same frame twice
            frames.append(depth.copy())
            last_ts = ts
    stack = np.stack(frames).astype(np.float32)
    valid = stack > 0
    valid_frac = valid.mean(axis=0)
    stack[~valid] = np.nan
    with warnings.catch_warnings():  # all-NaN pixels (never valid) are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stack, axis=0)
        std = np.nanstd(stack, axis=0)
    keep = valid_frac >= MIN_VALID_FRACTION
    depth_mm = np.where(keep, np.nan_to_num(med), 0).round().astype(np.uint16)

    for _ in range(3):
        kinect_read("ir")
    ir, _ = kinect_read("ir")

    ok_d = cv2.imwrite(str(out_dir / f"kinect_{pos}_depth_mm.png"), depth_mm)
    ok_i = cv2.imwrite(str(out_dir / f"kinect_{pos}_ir.png"), ir)
    if not (ok_d and ok_i):
        raise RuntimeError(f"Kinect write failed for {pos}: depth={ok_d} ir={ok_i}")
    np.savez_compressed(out_dir / f"kinect_{pos}_stats.npz",
                        std_mm=np.where(keep, std, np.nan).astype(np.float32),
                        valid_frac=valid_frac.astype(np.float32))

    return {"captured_at": datetime.now().isoformat(timespec="seconds"),
            "n_frames": len(frames),
            "valid_pixel_fraction": float(keep.mean()),
            "median_std_mm": float(np.nanmedian(std[keep])) if keep.any() else None,
            "ir_saturated_fraction": float((ir == 255).mean())}


def bump_check(a: np.ndarray, b: np.ndarray) -> dict:
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb, win)
    frac = float((np.abs(ga - gb) > CHANGE_LEVEL).mean())
    return {"shift_px": [round(dx, 3), round(dy, 3)], "frac_changed": round(frac, 5),
            "suspect": bool(np.hypot(dx, dy) > MAX_SHIFT_PX or frac > MAX_FRAC_CHANGED)}


def ask(msg: str) -> str:
    return input(f"\n{msg}\n  [Enter] capture   [s] skip   [q] quit > ").strip().lower()


def parse_args():
    p = argparse.ArgumentParser(description="Capture a stereo pair, then Kinect reference "
                                            "depth on keypress.")
    p.add_argument("--out", type=Path, default=ROOT,
                   help=f"base output directory; each sample gets a timestamped subfolder "
                        f"(default: {ROOT})")
    p.add_argument("--positions", nargs="+", default=["left", "right"],
                   help="Kinect positions to capture, in order (default: left right)")
    p.add_argument("--no-check", action="store_true",
                   help="skip the stereo re-capture bump check")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    base = args.out.expanduser().resolve()
    print(f"Output base folder: {base}")
    a = input("\nSet up the scene and move the Kinect out of both cameras' view.\n"
              "  [Enter] capture stereo pair   [q] quit > ").strip().lower()
    if a == "q":
        print("Quit before capturing; nothing saved.")
        return 0

    # Timestamp the folder at capture time, not script start.
    out = base / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    sample = {"folder": str(out), "positions_requested": args.positions, "kinect": {}}
    print(f"Capturing stereo pair into {out} ...")
    try:
        lock, meta, img_l, img_r = capture_stereo(out)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    sample["stereo_captured_at"] = datetime.now().isoformat(timespec="seconds")
    print(f"Stereo pair saved (right - left: {meta['right_minus_left_ms']:+.2f} ms)")

    try:
        for pos in args.positions:
            a = ask(f"Move the Kinect to the {pos.upper()} position. "
                    "Don't touch the rig or scene.")
            if a == "q":
                break
            if a == "s":
                continue
            print(f"Capturing Kinect ({pos}): {N_DEPTH_FRAMES} depth frames + IR...")
            sample["kinect"][pos] = capture_kinect(out, pos)
            k = sample["kinect"][pos]
            print(f"  valid pixels: {k['valid_pixel_fraction']:.1%}   "
                  f"IR saturated: {k['ir_saturated_fraction']:.1%}")
    except RuntimeError as e:
        print(e, file=sys.stderr)
        sample["kinect_error"] = str(e)
    finally:
        freenect.sync_stop()  # stop streaming so the IR projector isn't lighting the scene

    if sample["kinect"] and not args.no_check:
        a = ask("Move the Kinect out of both cameras' view, then re-capture the stereo pair "
                "to check nothing moved.")
        if a == "":
            time.sleep(0.5)
            try:
                _, _, chk_l, chk_r = capture_stereo(out, suffix="_check", lock=lock)
                sample["bump_check"] = {"left": bump_check(img_l, chk_l),
                                        "right": bump_check(img_r, chk_r)}
                if any(v["suspect"] for v in sample["bump_check"].values()):
                    print("WARNING: the re-capture differs from the original pair. The rig or "
                          "scene may have moved; consider discarding this sample.")
                    print(json.dumps(sample["bump_check"], indent=2))
                else:
                    print("Bump check passed.")
            except RuntimeError as e:
                print(f"Bump-check capture failed: {e}", file=sys.stderr)

    with open(out / "sample.json", "w") as f:
        json.dump(sample, f, indent=2)
    print(f"\nDone: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
