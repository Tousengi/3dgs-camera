"""本地服务：提供网页，把拖进来的图片用 SHARP 生成 3D 高斯，并把导出的画面编码成视频。

在装好 ml-sharp 的 Python 环境里运行：
    python server.py [--library 文件夹] [--out 文件夹] [--port 8766]
然后打开 http://127.0.0.1:8766

--library  可选，里面的 .ply 会直接列在素材列表里
--out      导出视频保存的位置，默认是「下载」文件夹
"""
from __future__ import annotations

import argparse
import hashlib
import io as pyio
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from plyfile import PlyData, PlyElement

from sharp.cli.predict import DEFAULT_MODEL_URL, predict_image
from sharp.models import PredictorParams, create_predictor
from sharp.utils import io as sharp_io
from sharp.utils.gaussians import save_ply

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
SCENES = ROOT / "scenes"                 # generated scenes and caches (not tracked)
LIB_CACHE = SCENES / "library.json"      # camera / depth info for library .ply files
MAX_SIDE = 2000                          # photos are downscaled to this before SHARP
LIBRARY: Path | None = None
OUT_DIR = Path.home() / "Downloads"
EXPORTS: dict[str, dict] = {}
lock = threading.Lock()
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
predictor = None


def load_model() -> None:
    global predictor
    print(f"Loading SHARP model on {device} ...", flush=True)
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=True))
    predictor.eval().to(device)
    print("Model ready.", flush=True)


def depth_stats(v) -> dict:
    z = np.abs(np.asarray(v["z"])); z = z[np.isfinite(z) & (z > 0)]
    zmin, zmed, zfar = (float(q) for q in np.quantile(z, [0.01, 0.5, 0.99]))
    return {"zmin": zmin, "zmed": zmed, "zfar": zfar}


def camera_of(ply: PlyData) -> dict:
    """Image size and focal length written by SHARP; otherwise assume 50 degrees vertical, 3:4."""
    names = {e.name for e in ply.elements}
    if "intrinsic" in names and "image_size" in names:
        K = np.array(ply["intrinsic"].data["intrinsic"]).reshape(3, 3)
        w, h = (int(x) for x in ply["image_size"].data["image_size"])
        return {"w": w, "h": h, "fy": float(K[1, 1])}
    return {"w": 1500, "h": 2000, "fy": float(1000 / np.tan(np.radians(25)))}


def save_scene(key: str, name: str, ply: PlyData) -> dict:
    out = SCENES / key
    out.mkdir(parents=True, exist_ok=True)
    v = ply["vertex"].data
    PlyData([PlyElement.describe(v, "vertex")], byte_order="<").write(str(out / "scene.ply"))
    meta = {"id": key, "name": name, **camera_of(ply), **depth_stats(v), "ply": f"scenes/{key}/scene.ply"}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    return meta


def process_image(data: bytes, filename: str) -> dict:
    key = hashlib.sha1(data).hexdigest()[:16]
    if (SCENES / key / "meta.json").exists():
        return json.loads((SCENES / key / "meta.json").read_text())
    tmp = Path(tempfile.mkdtemp())
    try:
        src = tmp / ("src" + (Path(filename).suffix.lower() or ".png"))
        src.write_bytes(data)
        pil = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        scale = min(1.0, MAX_SIDE / max(pil.size))
        if scale < 1:
            pil = pil.resize((round(pil.width * scale), round(pil.height * scale)), Image.LANCZOS)
        # keep EXIF so SHARP can read the focal length
        sharp_in = tmp / "photo.jpg"
        exif = Image.open(src).getexif()
        exif[0x0112] = 1  # orientation already applied
        pil.save(sharp_in, quality=95, exif=exif.tobytes())
        image, _, f_px = sharp_io.load_rgb(sharp_in)
        with lock:
            gaussians = predict_image(predictor, image, f_px, torch.device(device))
        raw = tmp / "raw.ply"
        save_ply(gaussians, f_px, (image.shape[0], image.shape[1]), raw)
        return save_scene(key, Path(filename).stem, PlyData.read(str(raw)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def process_ply(data: bytes, filename: str) -> dict:
    key = hashlib.sha1(data).hexdigest()[:16]
    if (SCENES / key / "meta.json").exists():
        return json.loads((SCENES / key / "meta.json").read_text())
    return save_scene(key, Path(filename).stem, PlyData.read(pyio.BytesIO(data)))


def library() -> list[dict]:
    items = []
    if LIBRARY and LIBRARY.is_dir():
        cache = json.loads(LIB_CACHE.read_text()) if LIB_CACHE.exists() else {}
        changed = False
        for f in sorted(LIBRARY.glob("*.ply")):
            ck = f"{f.name}:{f.stat().st_size}"
            m = cache.get(ck)
            if m is None:                   # first time: read camera and depth once and remember them
                ply = PlyData.read(str(f))
                m = {**camera_of(ply), **depth_stats(ply["vertex"].data)}
                cache[ck] = m; changed = True
            items.append({"id": "lib_" + f.stem, "name": f.stem, "lib": True, "ply": "lib/" + urllib.parse.quote(f.name), **m})
        if changed:
            LIB_CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    for mf in sorted(SCENES.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        m = json.loads(mf.read_text())
        if (mf.parent / "scene.ply").exists():
            items.append({k: m[k] for k in ("id", "name", "ply", "w", "h", "fy", "zmin", "zmed", "zfar")})
    return items


def export_start(cfg: dict) -> dict:
    eid = hashlib.sha1(f"{time.time()}{cfg}".encode()).hexdigest()[:12]
    EXPORTS[eid] = {"dir": Path(tempfile.mkdtemp(prefix="cam_export_")), **cfg}
    return {"id": eid}


def export_finish(eid: str) -> dict:
    job = EXPORTS.pop(eid)
    try:
        frames = sorted(job["dir"].glob("*.png"))
        if not frames:
            raise RuntimeError("没有收到画面")
        name = re.sub(r'[\\/:*?"<>|]+', "_", job.get("name") or "运镜")
        stamp = time.strftime("%m%d_%H%M%S")
        fps = str(job.get("fps", 60))
        src = ["-framerate", fps, "-i", str(job["dir"] / "%05d.png")]
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if job.get("format") == "mp4":
            out = OUT_DIR / f"{name}_运镜_{stamp}.mp4"
            enc = ["-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        else:
            out = OUT_DIR / f"{name}_运镜_{stamp}.mov"
            enc = ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le", "-vendor", "apl0"]
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *src, *enc, "-r", fps, str(out)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip()[-400:])
        return {"path": str(out), "frames": len(frames)}
    finally:
        shutil.rmtree(job["dir"], ignore_errors=True)


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/library":
            return self._json(200, json.dumps(library(), ensure_ascii=False).encode())
        if path.startswith("/lib/"):            # .ply files straight from the --library folder
            f = (LIBRARY / urllib.parse.unquote(path[5:])) if LIBRARY else None
            if f is None or f.parent != LIBRARY or f.suffix != ".ply" or not f.exists():
                return self._json(404, b'{"error":"not found"}')
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(f.stat().st_size))
            self.end_headers()
            with open(f, "rb") as fh:
                shutil.copyfileobj(fh, self.wfile)
            return
        return super().do_GET()

    def do_POST(self):
        path, _, query = self.path.partition("?")
        q = dict(urllib.parse.parse_qsl(query))
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(n)
            if path == "/api/export/start":
                return self._json(200, json.dumps(export_start(json.loads(data))).encode())
            if path == "/api/export/frame":
                job = EXPORTS[q["id"]]
                (job["dir"] / f"{int(q['i']):05d}.png").write_bytes(data)
                return self._json(200, b"{}")
            if path == "/api/export/finish":
                res = export_finish(q["id"])
                print("Exported", res["path"], flush=True)
                return self._json(200, json.dumps(res, ensure_ascii=False).encode())
            if path == "/api/export/cancel":
                job = EXPORTS.pop(q["id"], None)
                if job:
                    shutil.rmtree(job["dir"], ignore_errors=True)
                return self._json(200, b"{}")
            if path == "/api/process":
                filename = urllib.parse.unquote(self.headers.get("X-Filename", "image.png"))
                print(f"Processing {filename} ({n / 1e6:.1f} MB) ...", flush=True)
                meta = process_ply(data, filename) if filename.lower().endswith(".ply") else process_image(data, filename)
                print(f"Done: {meta['name']}", flush=True)
                return self._json(200, json.dumps(meta, ensure_ascii=False).encode())
        except Exception as e:  # report the reason to the page
            print("Error:", repr(e), flush=True)
            return self._json(500, json.dumps({"error": str(e)}, ensure_ascii=False).encode())
        return self._json(404, b'{"error":"not found"}')

    def _json(self, code, body):
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="3D高斯运镜")
    ap.add_argument("--library", type=Path, help="folder of .ply files to list as ready-made scenes")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="where exported videos are saved (default: ~/Downloads)")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    LIBRARY = args.library.expanduser().resolve() if args.library else None
    OUT_DIR = args.out.expanduser()
    SCENES.mkdir(exist_ok=True)
    load_model()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(ROOT)))
    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    httpd.serve_forever()
