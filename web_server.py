"""Simple HTTP server for the Binary Image Segmentation web UI."""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from cli import MODEL_REGISTRY, _load_checkpoint, _resolve_device
from PIL import Image

from src import config

WEB_DIR = Path(__file__).resolve().parent / "web"

_MODEL_CACHE: dict[str, torch.nn.Module] = {}
_IMG_TRANSFORM = T.Compose(
    [
        T.Resize(config.IMG_SIZE),
        T.ToTensor(),
        T.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ]
)


def _get_model(model_key: str, device: torch.device) -> torch.nn.Module:
    if model_key in _MODEL_CACHE:
        return _MODEL_CACHE[model_key]

    ckpt_path: Path = getattr(config, MODEL_REGISTRY[model_key]["ckpt"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Keep only the active model in memory to reduce RAM usage on small hosts (e.g. Render Free).
    _MODEL_CACHE.clear()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = _load_checkpoint(ckpt_path, device)
    model.to(device)
    model.eval()
    _MODEL_CACHE[model_key] = model
    return model


def _decode_base64_image(data_url: str) -> Image.Image:
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    image_bytes = base64.b64decode(encoded)
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def _encode_png_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_overlay(original: Image.Image, mask_arr: np.ndarray) -> Image.Image:
    orig_np = np.array(original, dtype=np.float32)
    overlay_np = orig_np.copy()
    fg = mask_arr > 0
    tint = np.array([56.0, 189.0, 248.0], dtype=np.float32)
    overlay_np[fg] = orig_np[fg] * 0.55 + tint * 0.45
    return Image.fromarray(overlay_np.astype(np.uint8))


def make_handler(device: torch.device):
    class SegmentationHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB_DIR), **kwargs)

        def end_headers(self) -> None:
            cors_origin = os.environ.get("CORS_ORIGIN", "*")
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.end_headers()

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/api/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path == "/api/models":
                models_info = []
                for key, info in MODEL_REGISTRY.items():
                    ckpt_path: Path = getattr(config, info["ckpt"])
                    models_info.append(
                        {
                            "key": key,
                            "display": info["display"],
                            "available": ckpt_path.exists(),
                        }
                    )
                self._send_json(200, {"models": models_info})
                return
            super().do_GET()

        def do_POST(self) -> None:
            if self.path != "/api/segment":
                self._send_json(404, {"error": "Not found"})
                return

            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))

                model_key = str(payload.get("model", "")).lower()
                if model_key not in MODEL_REGISTRY:
                    self._send_json(400, {"error": f"Unknown model '{model_key}'."})
                    return

                threshold = float(payload.get("threshold", config.PRED_THRESHOLD))
                image_data = payload.get("image")
                if not image_data:
                    self._send_json(400, {"error": "Missing image data."})
                    return

                orig_img = _decode_base64_image(image_data)
                input_tensor = _IMG_TRANSFORM(orig_img).unsqueeze(0).to(device)

                model = _get_model(model_key, device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    logits = model(input_tensor)["out"]
                    prob = torch.sigmoid(logits).squeeze(0).squeeze(0)
                    pred_small = (prob >= threshold).cpu().numpy().astype(np.uint8) * 255
                inference_ms = (time.perf_counter() - t0) * 1000.0

                mask_img = Image.fromarray(pred_small, mode="L").resize(
                    orig_img.size, resample=Image.Resampling.NEAREST
                )
                mask_arr = np.array(mask_img, dtype=np.uint8)
                overlay_img = _build_overlay(orig_img, mask_arr)
                foreground_pct = float((mask_arr > 0).mean() * 100.0)

                self._send_json(
                    200,
                    {
                        "model": MODEL_REGISTRY[model_key]["display"],
                        "device": str(device),
                        "inference_ms": inference_ms,
                        "foreground_pct": foreground_pct,
                        "mask": _encode_png_data_url(mask_img),
                        "overlay": _encode_png_data_url(overlay_img),
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return SegmentationHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Binary Image Segmentation web UI.")
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "127.0.0.1"),
        help="Host to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8000")),
        help="Port to listen on (default: 8000).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to run inference on (default: auto).",
    )
    args = parser.parse_args()

    device = _resolve_device(args.device)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(device))
    print(f"Serving web UI at http://{args.host}:{args.port} (device: {device})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()


if __name__ == "__main__":
    main()
