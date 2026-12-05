# Use OpenCV for accessing cameras
import json
import sys
import time
import cv2
#import os
from datetime import datetime
from pathlib import Path
from libcamera import controls
from picamera2 import Picamera2

ROOT = Path.home() / "Desktop" / "THIMBLE_Vision" / "labeled"
LEFT_IDX, RIGHT_IDX = 0, 1   # verify once by covering a lens (see notes)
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


def main() -> int:
    if len(Picamera2.global_camera_info()) < 2:
        print("Need two cameras; found:", Picamera2.global_camera_info(), file=sys.stderr)
        return 1
    left = right = None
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

    # Make the folder only once there is something to put in it. No colons: they break
    # on Windows / exFAT USB drives if you ever copy the dataset off the Pi.
    out = ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True, exist_ok=True)

    ok_l = cv2.imwrite(str(out / "image_left.png"), img_l)
    ok_r = cv2.imwrite(str(out / "image_right.png"), img_r)
    if not (ok_l and ok_r):
        print(f"Write failed: left={ok_l} right={ok_r} in {out}", file=sys.stderr)
        return 1

    dt_ms = (md_r["SensorTimestamp"] - md_l["SensorTimestamp"]) / 1e6
    keep = ("SensorTimestamp", "ExposureTime", "AnalogueGain", "ColourGains", "LensPosition")
    with open(out / "capture_meta.json", "w") as f:
        json.dump({"size": SIZE,
                   "left": {k: md_l.get(k) for k in keep},
                   "right": {k: md_r.get(k) for k in keep},
                   "right_minus_left_ms": dt_ms}, f, indent=2)

    print(f"Saved pair to {out} (right - left sensor time: {dt_ms:+.2f} ms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())