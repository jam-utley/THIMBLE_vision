#!/usr/bin/env python3
"""Capture a series of stereo pairs from two Picamera2 cameras.

Output layout:
    ROOT/<session timestamp>/
        session.json            # settings + locked exposure/gain/AWB, written once
        capture_meta.jsonl      # one JSON object per pair, appended as you go
        0000/image_left.png
        0000/image_right.png
        0001/...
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

N_PAIRS = 1000
TIME_BETWEEN_SHOTS = 1.0     # extra pause AFTER each pair is saved (time to move the rig)
PNG_COMPRESSION = 1          # 0-9. 0 = fastest/largest file. OpenCV's default is 1.

KEEP = ("SensorTimestamp", "ExposureTime", "AnalogueGain", "ColourGains", "LensPosition")
STAGES = ("capture", "copy", "png", "meta")


def open_cam(idx: int) -> Picamera2:
    cam = Picamera2(idx)
    # "RGB888" in Picamera2 is stored B,G,R per pixel, which is what cv2.imwrite expects
    cfg = cam.create_still_configuration(main={"size": SIZE, "format": "RGB888"})
    cam.configure(cfg)
    cam.set_controls({"AfMode": controls.AfModeEnum.Manual,
                      "LensPosition": LENS_POSITION})
    cam.start()
    return cam


def main() -> int:
    if len(Picamera2.global_camera_info()) < 2:
        print("Need two cameras; found:", Picamera2.global_camera_info(), file=sys.stderr)
        return 1

    left = right = None
    n_done = n_fail = 0
    totals = dict.fromkeys(STAGES, 0.0)   # seconds, summed over all pairs
    t_start = time.perf_counter()

    try:
        left, right = open_cam(LEFT_IDX), open_cam(RIGHT_IDX)
        time.sleep(WARMUP_S)

        # Take the left camera's converged exposure/gain/colour gains and apply them to both,
        # so photometric differences don't masquerade as disparity errors.
        md = left.capture_metadata()
        lock = {"AeEnable": False, "AwbEnable": False,
                "ExposureTime": md["ExposureTime"],
                "AnalogueGain": md["AnalogueGain"],
                "ColourGains": md["ColourGains"]}
        for cam in (left, right):
            cam.set_controls(lock)
        time.sleep(0.5)  # controls take a few frames to take effect

        out = ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out.mkdir(parents=True, exist_ok=True)

        # Per-session settings: written once, so "w" is correct here.
        with open(out / "session.json", "w") as f:
            json.dump({"size": SIZE, "lens_position": LENS_POSITION,
                       "left_idx": LEFT_IDX, "right_idx": RIGHT_IDX,
                       "png_compression": PNG_COMPRESSION,
                       "locked_controls": lock}, f, indent=2, default=str)

        png_params = [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]

        # Per-pair metadata: JSON Lines, opened once in append mode, one object per line.
        with open(out / "capture_meta.jsonl", "a") as meta_f:
            for i in range(N_PAIRS):
                t0 = time.perf_counter()
                req_l = left.capture_request()
                req_r = right.capture_request()
                t1 = time.perf_counter()
                try:
                    img_l, img_r = req_l.make_array("main"), req_r.make_array("main")
                    md_l, md_r = req_l.get_metadata(), req_r.get_metadata()
                finally:
                    req_l.release()
                    req_r.release()
                t2 = time.perf_counter()

                pair_dir = out / f"{i:04d}"          # zero-padded so folders sort correctly
                pair_dir.mkdir(exist_ok=True)
                ok_l = cv2.imwrite(str(pair_dir / "image_left.png"), img_l, png_params)
                ok_r = cv2.imwrite(str(pair_dir / "image_right.png"), img_r, png_params)
                if not (ok_l and ok_r):
                    n_fail += 1
                    print(f"Write failed: left={ok_l} right={ok_r} in {pair_dir}", file=sys.stderr)
                t3 = time.perf_counter()

                dt_ms = (md_r["SensorTimestamp"] - md_l["SensorTimestamp"]) / 1e6
                rec = {"index": i, "dir": pair_dir.name, "write_ok": bool(ok_l and ok_r),
                       "left": {k: md_l.get(k) for k in KEEP},
                       "right": {k: md_r.get(k) for k in KEEP},
                       "right_minus_left_ms": dt_ms}
                meta_f.write(json.dumps(rec, default=str) + "\n")
                meta_f.flush()   # so a crash at pair 900 still leaves 899 good lines
                t4 = time.perf_counter()

                for k, dt in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                    totals[k] += dt
                n_done += 1

                print(f"[{i + 1}/{N_PAIRS}] {pair_dir.name}  skew {dt_ms:+.2f} ms | "
                      f"capture {1e3 * (t1 - t0):.0f}  copy {1e3 * (t2 - t1):.0f}  "
                      f"png {1e3 * (t3 - t2):.0f}  meta {1e3 * (t4 - t3):.1f} ms")

                # Pause to move to a new position
                time.sleep(TIME_BETWEEN_SHOTS)

    except KeyboardInterrupt:
        print("\nStopped by user.", file=sys.stderr)

    finally:
        # Cameras are released once, after the loop (or on error / Ctrl-C)
        for cam in (left, right):
            if cam is not None:
                cam.stop()
                cam.close()

        if n_done:
            wall = time.perf_counter() - t_start
            overhead = sum(totals.values()) / n_done
            print(f"\n{n_done} pairs ({n_fail} write failures) in {wall / 60:.1f} min")
            print("Mean per pair: " + "  ".join(f"{k} {1e3 * v / n_done:.0f} ms" for k, v in totals.items()))
            print(f"Mean loop overhead (excluding the {TIME_BETWEEN_SHOTS:.1f} s sleep): {overhead:.2f} s")

    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
