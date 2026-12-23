"""Kaggle (T4): RTMW-l 384x288 whole-body keypoints on the ONNX Runtime CUDA execution provider, against the
MediaPipe Gesture Recognizer hands that service/signals.py runs today.

Models: RTMW-l `rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122` ONNX (MMPose, dynamic batch, 133 COCO-WholeBody
keypoints, 91-111 left hand, 112-132 right hand) and the app's `gesture_recognizer.task` (float16, sha256 checked
against models.lock). YOLOX-m `humanart` is timed only, as the person detector a full pipeline would need.
RTMW-l is evaluation only: its training sets include non-commercial data (notes/SOURCES.md).

Accuracy: COCO-WholeBody v1.0 val (annotations CC BY-NC, research use; COCO val2017 images, Flickr terms), every
non-crowd person with a labelled hand of at least 10 visible points and a hand box side of at least 16 px. Both
models see the same region, the ground-truth person box padded 1.25x: RTMW through its 288x384 affine crop,
MediaPipe letterboxed to 608x608 as in the app, IMAGE mode, two hands, detection confidence 0.55. RTMW was trained
on COCO-WholeBody train, so this val split is in its domain and not in MediaPipe's.
A ground-truth hand is matched to the nearest predicted hand of that person by centroid (greedy, each prediction
used once, accepted within one hand size), so handedness mistakes are not penalised for either model. A missed hand
scores 0. PCK@t counts visible points within t x the hand box's longer side. Intervals: 1,000 bootstrap resamples
of images. Speed: ms per frame (one person crop per frame) at batch 1, 8 and 32, fresh session per batch size,
GPU memory as nvidia-smi memory.used before the session and after the timed runs.
Outputs in /kaggle/working/vision/: keypoints.json (summary) and hands.jsonl (per-hand scores and predictions).
"""

import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

SMOKE = False
LIMIT = 12 if SMOKE else None
ITERS = 5 if SMOKE else 50
WARMUP = 2 if SMOKE else 10
BATCHES = (1, 8, 32)
RESAMPLES = 200 if SMOKE else 1000
START = time.time()

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime"], check=False)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu==1.32.0", "mediapipe==1.4.0"], check=True
)

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import requests

ort.preload_dlls()
OUT = "/kaggle/working/vision/"
WORK = "/tmp/vision/"
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
RTMW_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
    "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip"
)
YOLOX_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
GESTURE_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/"
    "gesture_recognizer.task"
)
GESTURE_SHA = "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482"
ANNOTATIONS = "https://drive.usercontent.google.com/download?id=1N6VgwKnj8DeyGXCvp1eYgNbRmw6jdfrb&export=download&confirm=t"
W, H = 288, 384
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
SIDE = 608
HANDS = {"left": 91, "right": 112}


def fetch(url, path):
    if not os.path.exists(path):
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    return path


def onnx_from_zip(url, name):
    folder = WORK + name
    if not os.path.exists(folder):
        with zipfile.ZipFile(fetch(url, folder + ".zip")) as z:
            z.extractall(folder)
    return next(
        os.path.join(root, f) for root, _, files in os.walk(folder) for f in files if f == "end2end.onnx"
    )


def gpu_mib():
    # The Kaggle GPU is not shared, and nvidia-smi inside the container does not list its processes reliably,
    # so the whole device's used memory stands for this process.
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True
    )
    return int(out.stdout.split()[0])


def session(path, device):
    if device == "cuda":
        s = ort.InferenceSession(path, providers=[("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})])
        assert s.get_providers()[0] == "CUDAExecutionProvider", s.get_providers()
        return s
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def rtmw_crop(rgb, box):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    sw, sh = w * 1.25, h * 1.25
    sw, sh = (sw, sw * H / W) if sw > sh * W / H else (sh * W / H, sh)
    s = W / sw
    m = np.float32([[s, 0, W / 2 - cx * s], [0, s, H / 2 - cy * s]])
    crop = cv2.warpAffine(rgb, m, (W, H), flags=cv2.INTER_LINEAR)
    return ((crop.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1), (cx, cy, s)


def rtmw_decode(simcc_x, simcc_y, frames):
    locs = np.stack([simcc_x.argmax(-1), simcc_y.argmax(-1)], -1).astype(np.float32) / 2
    scores = (simcc_x.max(-1) + simcc_y.max(-1)) / 2
    out = []
    for loc, (cx, cy, s) in zip(locs, frames):
        out.append(np.stack([(loc[:, 0] - W / 2) / s + cx, (loc[:, 1] - H / 2) / s + cy], -1))
    return np.array(out), scores


def mp_crop(rgb, box):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = SIDE / (max(w, h) * 1.25)
    m = np.float32([[s, 0, SIDE / 2 - cx * s], [0, s, SIDE / 2 - cy * s]])
    return np.ascontiguousarray(cv2.warpAffine(rgb, m, (SIDE, SIDE), flags=cv2.INTER_LINEAR)), (cx, cy, s)


def mp_hands(result, frame):
    cx, cy, s = frame
    return [
        np.array([[(p.x * SIDE - SIDE / 2) / s + cx, (p.y * SIDE - SIDE / 2) / s + cy] for p in hand])
        for hand in result.hand_landmarks
    ]


def score(gts, preds):
    """Greedy centroid matching of ground-truth hands to predicted hands; returns one row per ground-truth hand."""
    pairs = sorted(
        (np.linalg.norm(g["xy"][g["vis"]].mean(0) - p.mean(0)), i, j)
        for i, g in enumerate(gts)
        for j, p in enumerate(preds)
    )
    match, used = {}, set()
    for d, i, j in pairs:
        if i not in match and j not in used and d <= gts[i]["size"]:
            match[i] = j
            used.add(j)
    rows = []
    for i, g in enumerate(gts):
        if i not in match:
            rows.append({"found": False, "pck01": 0.0, "pck02": 0.0, "nme": None, "xy": None})
            continue
        p = preds[match[i]]
        err = np.linalg.norm(p[g["vis"]] - g["xy"][g["vis"]], axis=1) / g["size"]
        rows.append(
            {
                "found": True,
                "pck01": float((err <= 0.1).mean()),
                "pck02": float((err <= 0.2).mean()),
                "nme": float(err.mean()),
                "xy": np.round(p, 1).tolist(),
            }
        )
    return rows


def bootstrap(images, values, rng):
    """Mean over hands with a 95% interval from resampling images."""
    ids = sorted(set(images))
    index = {k: n for n, k in enumerate(ids)}
    sums, counts = np.zeros(len(ids)), np.zeros(len(ids))
    for k, v in zip(images, values):
        sums[index[k]] += v
        counts[index[k]] += 1
    draws = rng.integers(0, len(ids), (RESAMPLES, len(ids)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return {
        "mean": round(float(sums.sum() / counts.sum()), 4),
        "ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
        "hands": int(counts.sum()),
        "images": len(ids),
    }


print("ort", ort.__version__, ort.get_available_providers(), "mediapipe", mp.__version__, flush=True)
gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True
).stdout.strip()
with open("/proc/cpuinfo") as f:
    cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), "?")
print(gpu, "|", cpu, os.cpu_count(), "cores", flush=True)

task = fetch(GESTURE_URL, WORK + "gesture.task")
with open(task, "rb") as f:
    assert hashlib.sha256(f.read()).hexdigest() == GESTURE_SHA, "gesture.task differs from models.lock"
rtmw_path = onnx_from_zip(RTMW_URL, "rtmw")
yolox_path = onnx_from_zip(YOLOX_URL, "yolox")

with open(fetch(ANNOTATIONS, WORK + "coco_wholebody_val_v1.0.json")) as f:
    coco = json.load(f)
files = {im["id"]: im["file_name"] for im in coco["images"]}
people = {}
for a in coco["annotations"]:
    if a["iscrowd"]:
        continue
    hands = []
    for side in HANDS:
        k = np.array(a[side + "hand_kpts"], np.float32).reshape(21, 3)
        size = max(a[side + "hand_box"][2:])
        vis = k[:, 2] > 0
        if a[side + "hand_valid"] and vis.sum() >= 10 and size >= 16:
            hands.append({"side": side, "xy": k[:, :2], "vis": vis, "size": float(size)})
    if hands:
        people.setdefault(a["image_id"], []).append((a["id"], a["bbox"], hands))
image_ids = sorted(people)[:LIMIT]
print(len(image_ids), "images,", sum(len(h) for i in image_ids for _, _, h in people[i]), "hands", flush=True)


def load(image_id):
    r = requests.get("http://images.cocodataset.org/val2017/" + files[image_id], timeout=120)
    r.raise_for_status()
    return image_id, cv2.cvtColor(cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


with ThreadPoolExecutor(16) as pool:
    pictures = dict(pool.map(load, image_ids))

samples = []
for image_id in image_ids:
    for ann_id, box, hands in people[image_id]:
        x, frame = rtmw_crop(pictures[image_id], box)
        crop, mp_frame = mp_crop(pictures[image_id], box)
        samples.append({"image": image_id, "ann": ann_id, "hands": hands, "x": x, "frame": frame, "mp": crop, "mp_frame": mp_frame})
del pictures
print(len(samples), "person crops", flush=True)

pose = session(rtmw_path, "cuda")
for n in range(0, len(samples), 32):
    chunk = samples[n : n + 32]
    sx, sy = pose.run(None, {"input": np.stack([s["x"] for s in chunk])})
    kps, scores = rtmw_decode(sx, sy, [s["frame"] for s in chunk])
    for s, kp, sc in zip(chunk, kps, scores):
        s["rtmw"] = [kp[i : i + 21] for i in HANDS.values()]
        s["rtmw_score"] = [float(sc[i : i + 21].mean()) for i in HANDS.values()]
del pose
gc.collect()

v = mp.tasks.vision


def recognizer(mode):
    return v.GestureRecognizer.create_from_options(
        v.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=task),
            num_hands=2,
            running_mode=mode,
            min_hand_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )
    )


image_ms = []
with recognizer(v.RunningMode.IMAGE) as model:
    model.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=samples[0]["mp"]))
    for s in samples:
        t = time.perf_counter()
        result = model.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=s["mp"]))
        image_ms.append((time.perf_counter() - t) * 1000)
        s["mediapipe"] = mp_hands(result, s["mp_frame"])
with recognizer(v.RunningMode.VIDEO) as model:
    t = time.perf_counter()
    for n, s in enumerate(samples):
        model.recognize_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=s["mp"]), n * 200)
    video_ms = (time.perf_counter() - t) * 1000 / len(samples)

rows = []
for s in samples:
    by_method = {"rtmw": score(s["hands"], s["rtmw"]), "mediapipe": score(s["hands"], s["mediapipe"])}
    for i, g in enumerate(s["hands"]):
        rows.append(
            {
                "image": s["image"],
                "ann": s["ann"],
                "side": g["side"],
                "size": g["size"],
                "visible": int(g["vis"].sum()),
                "rtmw_hand_score": round(s["rtmw_score"][list(HANDS).index(g["side"])], 4),
                **{f"{m}_{k}": r[i][k] for m, r in by_method.items() for k in r[i]},
            }
        )
with open(OUT + "hands.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)

rng = np.random.default_rng(5)
accuracy = {}
for name, keep in {"all": lambda r: True, "hand >= 32 px": lambda r: r["size"] >= 32, "hand < 32 px": lambda r: r["size"] < 32}.items():
    part = [r for r in rows if keep(r)]
    if not part:
        continue
    images = [r["image"] for r in part]
    accuracy[name] = {
        metric: {
            "rtmw": bootstrap(images, [r["rtmw_" + metric] for r in part], rng),
            "mediapipe": bootstrap(images, [r["mediapipe_" + metric] for r in part], rng),
            "rtmw_minus_mediapipe": bootstrap(images, [r["rtmw_" + metric] - r["mediapipe_" + metric] for r in part], rng),
        }
        for metric in ("pck02", "pck01", "found")
    }
    found = [r for r in part if r["rtmw_found"] and r["mediapipe_found"]]
    accuracy[name]["nme_both_found"] = {
        "hands": len(found),
        "rtmw_median": round(float(np.median([r["rtmw_nme"] for r in found])), 4) if found else None,
        "mediapipe_median": round(float(np.median([r["mediapipe_nme"] for r in found])), 4) if found else None,
    }
print(json.dumps(accuracy, indent=1), flush=True)

batch_input = np.stack([samples[n % len(samples)]["x"] for n in range(max(BATCHES))])
speed = {}
for device, batches in (("cuda", BATCHES), ("cpu", (1,))):
    for b in batches:
        before = gpu_mib()
        sess = session(rtmw_path, device)
        x = batch_input[:b]
        iters = ITERS if device == "cuda" else max(2, ITERS // 5)
        for _ in range(WARMUP if device == "cuda" else 1):
            sess.run(None, {"input": x})
        t = time.perf_counter()
        for _ in range(iters):
            sess.run(None, {"input": x})
        model_ms = (time.perf_counter() - t) * 1000 / iters
        # End to end means a 608x608 app frame in, decoded keypoints out: affine crop, normalise, run, decode.
        t = time.perf_counter()
        done = 0
        for n in range(0, len(samples), b):
            chunk = samples[n : n + b]
            xs = np.stack([rtmw_crop(c["mp"], (0, 0, SIDE, SIDE))[0] for c in chunk])
            sx, sy = sess.run(None, {"input": xs})
            rtmw_decode(sx, sy, [(SIDE / 2, SIDE / 2, 1.0)] * len(chunk))
            done += len(chunk)
        speed[f"rtmw_{device}_batch{b}"] = {
            "model_ms_per_batch": round(model_ms, 2),
            "model_ms_per_frame": round(model_ms / b, 2),
            "end_to_end_ms_per_frame": round((time.perf_counter() - t) * 1000 / done, 2),
            "gpu_mib_before_session": before,
            "gpu_mib_after_run": gpu_mib(),
        }
        print(f"rtmw {device} b{b}", speed[f"rtmw_{device}_batch{b}"], flush=True)
        del sess
        gc.collect()

det = session(yolox_path, "cuda")
shape = det.get_inputs()[0].shape
dx = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32) * 255
for _ in range(WARMUP):
    det.run(None, {det.get_inputs()[0].name: dx})
t = time.perf_counter()
for _ in range(ITERS):
    det.run(None, {det.get_inputs()[0].name: dx})
speed["yolox_m_cuda_batch1"] = {"input_shape": [str(d) for d in shape], "model_ms_per_frame": round((time.perf_counter() - t) * 1000 / ITERS, 2), "gpu_mib": gpu_mib()}
speed["mediapipe_cpu_image_mode"] = {"ms_per_frame_mean": round(float(np.mean(image_ms)), 2), "ms_per_frame_p50": round(float(np.median(image_ms)), 2)}
speed["mediapipe_cpu_video_mode"] = {"ms_per_frame_mean": round(video_ms, 2)}
print(json.dumps(speed, indent=1), flush=True)

with open(OUT + "keypoints.json", "w") as f:
    json.dump(
        {
            "smoke": SMOKE,
            "environment": {"gpu": gpu, "cpu": cpu, "cores": os.cpu_count(), "onnxruntime": ort.__version__, "mediapipe": mp.__version__},
            "data": {"set": "COCO-WholeBody v1.0 val", "images": len(image_ids), "person_crops": len(samples), "hands": len(rows)},
            "accuracy": accuracy,
            "speed": speed,
            "seconds": round(time.time() - START),
        },
        f,
        indent=1,
    )
print("done in", round(time.time() - START), "s", flush=True)
