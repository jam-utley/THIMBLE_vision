#!/usr/bin/env python3
"""Synced stereo capture from a moving cart, for teacher-student distillation.

- Both cameras stream at a fixed frame rate with libcamera software sync
  (left = server, right = client). Pairs are matched by SensorTimestamp.
- Exposure: auto-exposure meters once, then a simple controller on the LEFT image
  sets ONE exposure/gain that is applied to BOTH cameras, with a hard exposure cap
  (motion blur budget). White balance is locked after warm-up.
- One pair is saved every SAVE_INTERVAL_S. PNG writing happens in a background
  thread, so slow writes don't disturb the capture cadence.
- Images are saved raw (unrectified). Rectify offline with the calibration taken
  at the SAME sensor mode, size and LensPosition.

Output:
    ROOT/<timestamp>/session.json        settings + first-frame metadata (written once)
    ROOT/<timestamp>/capture_meta.jsonl  one JSON object per pair (appended)
    ROOT/<timestamp>/0000/image_left.png, image_right.png, ...

Stop early with Ctrl-C; everything captured so far is kept.
"""
import json
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
from libcamera import controls
from picamera2 import Picamera2

# ------------------------------------------------------------------ settings
ROOT = Path.home() / "Desktop" / "THIMBLE_Vision" / "unlabeled"
LEFT_IDX, RIGHT_IDX = 0, 1     # verify once by covering a lens

SIZE = (2304, 1296)            # full-FOV 2x2-binned sensor mode (56 fps max)
FPS = 30.0                     # fixed; sync needs both cameras at the same rate, below the mode max
# Dioptres per camera (0.0 = infinity). Pick with focus_sweep.py, then calibrate at these
# EXACT values. The two modules' focus scales are nominal, so they may need different values.
LENS_POSITIONS = {LEFT_IDX: 0.8, RIGHT_IDX: 0.8}

N_PAIRS = 1000
SAVE_INTERVAL_S = 1.0          # save one pair per second from the 30 fps stream
START_DELAY_S = 5.0            # time to get the cart moving after launch
WARMUP_S = 2.0                 # let AE / AWB converge before switching to manual

EXPOSURE_CAP_US = 8000         # motion-blur budget; placeholder until THIMBLE's angular rates are known
MIN_EXPOSURE_US = 100
MAX_GAIN = 8.0                 # noise budget (clipped to what the sensor allows)
TARGET_MEAN = 100.0            # 8-bit mean brightness the exposure controller aims for

MAX_SKEW_MS = 1.0              # synced pairs further apart than this get re-grabbed
SYNC_TIMEOUT_S = 30.0
REQUIRE_SYNC = True            # abort if sync never reports ready
SYNC_FRAMES = 100              # frames the server runs before declaring sync ready (min 100)

PNG_COMPRESSION = 1            # 0-9; 0 = fastest / largest
BUFFER_COUNT = 4               # per camera; lower if buffer allocation fails
WRITE_QUEUE = 16               # pairs allowed to wait for the writer thread

KEEP = ("SensorTimestamp", "ExposureTime", "AnalogueGain", "DigitalGain", "ColourGains",
        "LensPosition", "FrameDuration", "Lux", "SyncReady", "SyncTimer")

# libcamera enum values (controls::rpi::SyncMode, ExposureTimeMode, AnalogueGainMode)
SYNC_SERVER, SYNC_CLIENT = 1, 2
MODE_MANUAL = 1
FRAME_US = int(round(1e6 / FPS))


# ------------------------------------------------------------------ helpers
def open_cam(idx: int, sync_mode: int) -> Picamera2:
    cam = Picamera2(idx)
    cc = cam.camera_controls
    ctrl = {"FrameDurationLimits": (FRAME_US, FRAME_US),
            "AfMode": controls.AfModeEnum.Manual,
            "LensPosition": LENS_POSITIONS[idx]}
    if "SyncMode" in cc:
        ctrl["SyncMode"] = sync_mode
    if "SyncFrames" in cc:
        ctrl["SyncFrames"] = max(SYNC_FRAMES, cc["SyncFrames"][0])
    cfg = cam.create_video_configuration(
        main={"size": SIZE, "format": "RGB888"},      # stored B,G,R per pixel = what cv2.imwrite expects
        sensor={"output_size": SIZE, "bit_depth": 10},  # force the full-FOV binned mode
        buffer_count=BUFFER_COUNT,
        controls=ctrl)
    cam.configure(cfg)
    return cam


def manual_controls(cam: Picamera2, exposure_us: float, gain: float, colour_gains) -> dict:
    """Manual exposure/gain/white balance, using whichever control names this libcamera has."""
    cc = cam.camera_controls
    c = {"ExposureTime": int(exposure_us), "AnalogueGain": float(gain),
         "ColourGains": tuple(colour_gains)}
    if "ExposureTimeMode" in cc:
        c["ExposureTimeMode"] = MODE_MANUAL
        if "AnalogueGainMode" in cc:
            c["AnalogueGainMode"] = MODE_MANUAL
    elif "AeEnable" in cc:
        c["AeEnable"] = False
    if "AwbEnable" in cc:
        c["AwbEnable"] = False
    return c


def split_exposure(total: float, gain_min: float, gain_max: float):
    """Turn exposure*gain into (exposure, gain): exposure first up to the cap, then gain."""
    exp = min(max(total / gain_min, MIN_EXPOSURE_US), EXPOSURE_CAP_US)
    gain = min(max(total / exp, gain_min), gain_max)
    return exp, gain


def update_total(total: float, img):
    """One damped step of a mean-brightness controller, metered on a subsampled image."""
    mean = float(img[::16, ::16].mean())
    ratio = min(max(TARGET_MEAN / max(mean, 1.0), 0.5), 2.0)
    return total * ratio ** 0.5, mean


def wait_for_sync(cams, timeout_s: float) -> bool:
    t_end = time.monotonic() + timeout_s
    ready = [False] * len(cams)
    while time.monotonic() < t_end:
        for k, cam in enumerate(cams):
            if not ready[k] and cam.capture_metadata().get("SyncReady"):
                ready[k] = True
        if all(ready):
            return True
    return False


def grab_pair(left: Picamera2, right: Picamera2, max_skew_ns: int, tries: int = 6):
    """Grab one request from each camera, re-grabbing the older one until timestamps match."""
    rl, rr = left.capture_request(), right.capture_request()
    for _ in range(tries):
        tl, tr = rl.get_metadata()["SensorTimestamp"], rr.get_metadata()["SensorTimestamp"]
        if abs(tr - tl) <= max_skew_ns:
            return rl, rr, (tr - tl) / 1e6, True
        if tl < tr:
            rl.release()
            rl = left.capture_request()
        else:
            rr.release()
            rr = right.capture_request()
    tl, tr = rl.get_metadata()["SensorTimestamp"], rr.get_metadata()["SensorTimestamp"]
    return rl, rr, (tr - tl) / 1e6, abs(tr - tl) <= max_skew_ns


def writer(q: queue.Queue, meta_path: Path, stats: dict):
    params = [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]
    with open(meta_path, "a") as mf:
        while True:
            item = q.get()
            if item is None:
                break
            pair_dir, img_l, img_r, rec = item
            t0 = time.perf_counter()
            pair_dir.mkdir(exist_ok=True)
            ok_l = cv2.imwrite(str(pair_dir / "image_left.png"), img_l, params)
            ok_r = cv2.imwrite(str(pair_dir / "image_right.png"), img_r, params)
            rec["write_ok"] = bool(ok_l and ok_r)
            rec["write_ms"] = round(1e3 * (time.perf_counter() - t0), 1)
            if not rec["write_ok"]:
                stats["fail"] += 1
                print(f"Write failed: left={ok_l} right={ok_r} in {pair_dir}", file=sys.stderr)
            mf.write(json.dumps(rec, default=str) + "\n")
            mf.flush()
            stats["written"] += 1


def close_enough(a, b, tol):
    return a is not None and b is not None and abs(a - b) <= tol


# ------------------------------------------------------------------ main
def main() -> int:
    if len(Picamera2.global_camera_info()) < 2:
        print("Need two cameras; found:", Picamera2.global_camera_info(), file=sys.stderr)
        return 1

    left = right = None
    wt = None
    q: queue.Queue = queue.Queue(maxsize=WRITE_QUEUE)
    stats = {"written": 0, "fail": 0}
    n_saved = n_unmatched = n_dropped = 0
    t_start = time.monotonic()

    try:
        # Sync clients must start before the server.
        right = open_cam(RIGHT_IDX, SYNC_CLIENT)
        left = open_cam(LEFT_IDX, SYNC_SERVER)
        sync_supported = "SyncMode" in left.camera_controls
        right.start()
        left.start()

        synced = False
        if sync_supported:
            print("Waiting for camera sync ...")
            synced = wait_for_sync((left, right), SYNC_TIMEOUT_S)
        if not synced:
            msg = ("Cameras did NOT report sync ready" if sync_supported
                   else "This libcamera has no SyncMode control")
            if REQUIRE_SYNC:
                print(msg + " - aborting (set REQUIRE_SYNC = False to capture unsynced).",
                      file=sys.stderr)
                return 1
            print(msg + " - continuing UNSYNCED; pairs matched by nearest timestamp.",
                  file=sys.stderr)
        else:
            print("Sync ready.")

        # Let AE/AWB converge, then go manual with one shared exposure for both cameras.
        time.sleep(WARMUP_S)
        md = left.capture_metadata()
        g = left.camera_controls["AnalogueGain"]
        gain_min, gain_max = float(g[0]), min(MAX_GAIN, float(g[1]))
        total = md["ExposureTime"] * md["AnalogueGain"]
        colour_gains = md["ColourGains"]
        exp, gain = split_exposure(total, gain_min, gain_max)
        total = exp * gain
        for cam in (left, right):
            cam.set_controls(manual_controls(cam, exp, gain, colour_gains))
        time.sleep(0.5)  # controls take a few frames to take effect

        out = ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "session.json", "w") as f:
            json.dump({"size": SIZE, "fps": FPS, "lens_positions": LENS_POSITIONS,
                       "left_idx": LEFT_IDX, "right_idx": RIGHT_IDX,
                       "synced": synced, "sync_supported": sync_supported,
                       "save_interval_s": SAVE_INTERVAL_S,
                       "exposure_cap_us": EXPOSURE_CAP_US, "max_gain": gain_max,
                       "target_mean": TARGET_MEAN, "png_compression": PNG_COMPRESSION,
                       "metered_auto": {k: md.get(k) for k in ("ExposureTime", "AnalogueGain", "ColourGains")},
                       "first_frame_metadata": {"left": left.capture_metadata(),
                                                "right": right.capture_metadata()}},
                      f, indent=2, default=str)

        wt = threading.Thread(target=writer, args=(q, out / "capture_meta.jsonl", stats), daemon=True)
        wt.start()

        if START_DELAY_S > 0:
            print(f"Starting in {START_DELAY_S:.0f} s - get the cart moving.")
            time.sleep(START_DELAY_S)

        max_skew_ns = int(MAX_SKEW_MS * 1e6) if synced else int(FRAME_US * 1e3 / 2)
        next_t = time.monotonic()
        for i in range(N_PAIRS):
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            next_t += SAVE_INTERVAL_S

            rl, rr, dt_ms, matched = grab_pair(left, right, max_skew_ns)
            try:
                img_l, img_r = rl.make_array("main"), rr.make_array("main")
                md_l, md_r = rl.get_metadata(), rr.get_metadata()
            finally:
                rl.release()
                rr.release()
            n_unmatched += not matched

            # Exposure controller: meter the left image, apply the SAME values to both cameras.
            total, mean = update_total(total, img_l)
            exp, gain = split_exposure(total, gain_min, gain_max)
            total = exp * gain
            for cam in (left, right):
                cam.set_controls({"ExposureTime": int(exp), "AnalogueGain": float(gain)})

            exposure_match = (close_enough(md_l.get("ExposureTime"), md_r.get("ExposureTime"), 50)
                              and close_enough(md_l.get("AnalogueGain"), md_r.get("AnalogueGain"), 0.01))
            rec = {"index": i, "dir": f"{i:04d}", "t_monotonic": time.monotonic(),
                   "right_minus_left_ms": dt_ms, "matched": matched,
                   "exposure_match": exposure_match, "left_mean": round(mean, 1),
                   "left": {k: md_l.get(k) for k in KEEP},
                   "right": {k: md_r.get(k) for k in KEEP}}
            try:
                q.put((out / f"{i:04d}", img_l, img_r, rec), timeout=10)
                n_saved += 1
            except queue.Full:
                n_dropped += 1
                print("Writer can't keep up - pair dropped. Lower PNG_COMPRESSION or "
                      "raise SAVE_INTERVAL_S.", file=sys.stderr)

            flags = ("" if matched else " UNMATCHED") + ("" if exposure_match else " EXP-MISMATCH")
            print(f"[{i + 1}/{N_PAIRS}] skew {dt_ms:+.3f} ms | exp {md_l.get('ExposureTime', 0) / 1e3:.2f} ms "
                  f"gain {md_l.get('AnalogueGain', 0):.2f} | mean {mean:.0f} | queue {q.qsize()}{flags}")

    except KeyboardInterrupt:
        print("\nStopped by user.", file=sys.stderr)

    finally:
        for cam in (left, right):
            if cam is not None:
                try:
                    cam.stop()
                finally:
                    cam.close()
        if wt is not None:
            print("Finishing writes ...")
            q.put(None)
            wt.join()
        print(f"\nQueued {n_saved} pairs, wrote {stats['written']} ({stats['fail']} write failures), "
              f"{n_unmatched} unmatched, {n_dropped} dropped, "
              f"{(time.monotonic() - t_start) / 60:.1f} min total.")

    return 0 if (stats["fail"] == 0 and n_dropped == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
