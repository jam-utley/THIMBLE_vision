#!/usr/bin/env python3
"""Capture one stereo pair from two Camera Module 3 cameras on a Raspberry Pi 5.

Uses Picamera2 (libcamera) instead of cv2.VideoCapture, locks focus/exposure/
white balance so both cameras match, and saves capture metadata next to the
images so the left/right timing offset can be checked later.

Run directly for a stereo pair only, or import capture_stereo() (capture_sample.py does).
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
from libcamera import controls
from picamera2 import Picamera2

ROOT = Path.home() / "Desktop" / "THIMBLE_Vision" / "labeled"
LEFT_IDX, RIGHT_IDX = 0, 1   # verify once by covering a lens
SIZE = (2304, 1296)          # use the SAME mode you calibrate and run with; check cam.sensor_modes
LENS_POSITION = 0.0          # dioptres (0.0 = infinity). Fixed focus = fixed intrinsics.
WARMUP_S = 1.0               # let auto-exposure / AWB settle before locking


def open_cam(idx: int) -> Picamera2:
    cam = Picamera2(idx)
    # "RGB888" in Picamera2 is stored B,G,R per pixel, which is what cv2.imwrite expects
    cfg = cam.create_still_configuration(main={"size": SIZE, "format": "RGB888"})
    cam.configure(cfg)
    cam.set_controls({"AfMode": controls.AfModeEnum.Manual,
                      "LensPosition": LENS_POSITION})
    cam.start()
    return cam


def capture_stereo(out_dir: Path, suffix: str = "", lock: dict | None = None):
    """Capture one stereo pair into out_dir as image_left{suffix}.png / image_right{suffix}.png.

    If `lock` is None, auto-exposure/AWB converge on the left camera and the result is applied
    to both cameras. Pass a previous `lock` to re-use identical settings (e.g. for a re-capture
    that will be compared against the first pair).

    Returns (lock, meta, img_left, img_right).
    """
    if len(Picamera2.global_camera_info()) < 2:
        raise RuntimeError(f"Need two cameras; found: {Picamera2.global_camera_info()}")

    left = right = None
    try:
        left, right = open_cam(LEFT_IDX), open_cam(RIGHT_IDX)
        if lock is None:
            time.sleep(WARMUP_S)
            md = left.capture_metadata()
            lock = {"AeEnable": False, "AwbEnable": False,
                    "ExposureTime": md["ExposureTime"],
                    "AnalogueGain": md["AnalogueGain"],
                    "ColourGains": tuple(md["ColourGains"])}
        for cam in (left, right):
            cam.set_controls(lock)
        time.sleep(0.5)  # controls take a few frames to take effect

        req_l = left.capture_request()
        req_r = right.capture_request()
        try:
            img_l, img_r = req_l.make_array("main"), req_r.make_array("main")
            md_l, md_r = req_l.get_metadata(), req_r.get_metadata()
        finally:
            req_l.release()
            req_r.release()
    finally:
        for cam in (left, right):
            if cam is not None:
                cam.stop()
                cam.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    ok_l = cv2.imwrite(str(out_dir / f"image_left{suffix}.png"), img_l)
    ok_r = cv2.imwrite(str(out_dir / f"image_right{suffix}.png"), img_r)
    if not (ok_l and ok_r):
        raise RuntimeError(f"Write failed: left={ok_l} right={ok_r} in {out_dir}")

    keep = ("SensorTimestamp", "ExposureTime", "AnalogueGain", "ColourGains", "LensPosition")
    meta = {"size": SIZE,
            "left": {k: md_l.get(k) for k in keep},
            "right": {k: md_r.get(k) for k in keep},
            "right_minus_left_ms": (md_r["SensorTimestamp"] - md_l["SensorTimestamp"]) / 1e6}
    with open(out_dir / f"capture_meta{suffix}.json", "w") as f:
        json.dump(meta, f, indent=2)
    return lock, meta, img_l, img_r


def main() -> int:
    # No colons in the name: they break on Windows / exFAT drives.
    out = ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    try:
        _, meta, _, _ = capture_stereo(out)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"Saved pair to {out} (right - left sensor time: {meta['right_minus_left_ms']:+.2f} ms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
