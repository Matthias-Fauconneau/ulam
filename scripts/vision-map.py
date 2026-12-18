#!/opt/ml-venv/bin/python
import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HOME", "/var/cache/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import OpenEXR
import torch
from accelerate import cpu_offload
from PIL import Image
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    DepthProForDepthEstimation,
    DepthProImageProcessor,
)

def write_exr_rgb(path: Path, rgb_f32: np.ndarray) -> None:
    arr = np.ascontiguousarray(rgb_f32, dtype=np.float32)
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {"RGB": arr}) as out:
        out.write(str(path))

def load_rgb_composited(image_path: Path, bg: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Load an image and alpha-blend any transparency onto a solid background."""
    img = Image.open(image_path)
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        base = Image.new("RGBA", rgba.size, (*bg, 255))
        return Image.alpha_composite(base, rgba).convert("RGB")
    return img.convert("RGB")


def detect_and_crop(image_path: Path, prompt: str, padding: float, max_area: float, min_size: int, out_dir: Path, prefix: str) -> Path:
    orig_img = load_rgb_composited(image_path)
    w, h = orig_img.size

    det_id = "openmmlab-community/mm_grounding_dino_large_all"
    proc = AutoProcessor.from_pretrained(det_id)
    det = AutoModelForZeroShotObjectDetection.from_pretrained(det_id, dtype=torch.float16).to("cuda").eval()

    labels = [p.strip() for p in prompt.split(".") if p.strip()]
    inputs = proc(
        images=orig_img,
        text=[labels],
        size={"shortest_edge": 480, "longest_edge": 800},
        return_tensors="pt",
    ).to("cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        outputs = det(**inputs)

    results = proc.post_process_grounded_object_detection(
        outputs,
        text_labels=[labels],
        threshold=0.20,
        target_sizes=[(h, w)],
    )[0]

    if len(results["boxes"]) == 0:
        raise RuntimeError(f"No detection found for prompt: {prompt!r}")

    img_area = float(w * h)
    boxes = results["boxes"].tolist()
    scores = [float(s.item()) for s in results["scores"]]
    valid = [i for i, b in enumerate(boxes) if ((b[2] - b[0]) * (b[3] - b[1])) <= max_area * img_area]
    chosen = valid if valid else [max(range(len(boxes)), key=lambda i: scores[i])]

    if len(labels) > 1 and len(chosen) > 1:
        x1 = min(boxes[i][0] for i in chosen)
        y1 = min(boxes[i][1] for i in chosen)
        x2 = max(boxes[i][2] for i in chosen)
        y2 = max(boxes[i][3] for i in chosen)
        best_score = max(scores[i] for i in chosen)
    else:
        best_idx = max(chosen, key=lambda i: scores[i])
        x1, y1, x2, y2 = boxes[best_idx]
        best_score = scores[best_idx]

    bw, bh = x2 - x1, y2 - y1
    target_w = max(bw * (1.0 + 2.0 * padding), float(min(min_size, w)))
    target_h = max(bh * (1.0 + 2.0 * padding), float(min(min_size, h)))
    mid_x = 0.5 * (x1 + x2)
    mid_y = 0.5 * (y1 + y2)
    cx1 = int(round(mid_x - 0.5 * target_w))
    cy1 = int(round(mid_y - 0.5 * target_h))
    cx1 = max(0, min(cx1, w - int(round(target_w))))
    cy1 = max(0, min(cy1, h - int(round(target_h))))
    cx2 = min(w, cx1 + int(round(target_w)))
    cy2 = min(h, cy1 + int(round(target_h)))

    crop_path = out_dir / f"{prefix}_crop.png"
    bbox_path = out_dir / f"{prefix}_bbox.json"
    orig_img.crop((cx1, cy1, cx2, cy2)).save(crop_path)
    bbox_path.write_text(
        json.dumps(
            {
                "prompt": prompt,
                "score": best_score,
                "source_size": [w, h],
                "crop_box": [cx1, cy1, cx2, cy2],
            },
            indent=2,
        )
    )

    del det, proc, inputs, outputs
    gc.collect()
    torch.cuda.empty_cache()
    return crop_path

def estimate_depth_and_normals(crop_path: Path, out_dir: Path, prefix: str) -> tuple[Path, Path]:
    img = load_rgb_composited(crop_path)
    w, h = img.size

    model_id = "apple/DepthPro-hf"
    proc = DepthProImageProcessor.from_pretrained(model_id)
    model = DepthProForDepthEstimation.from_pretrained(model_id, dtype=torch.float16).eval()
    cpu_offload(model, execution_device="cuda")

    inputs = proc(images=img, return_tensors="pt").to("cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(**inputs)

    post = proc.post_process_depth_estimation(out, target_sizes=[(h, w)])[0]
    d = post["predicted_depth"].float()
    disp = 1.0 / d.clamp(min=1e-3)

    lo = torch.quantile(disp, 0.25)
    hi = torch.quantile(disp, 0.99)
    unclamped = ((disp - lo) / (hi - lo).clamp(min=1e-6)).cpu().numpy()
    depth_norm = np.clip(unclamped, 0.0, 1.0).astype(np.float32)

    depth_exr = out_dir / (f"{prefix}_depth.exr" if prefix != "crop" else "depth.exr")
    normals_exr = out_dir / (f"{prefix}_normals.exr" if prefix != "crop" else "normals.exr")

    write_exr_rgb(depth_exr, np.repeat(depth_norm[:, :, None], 3, axis=2))

    grad_scale = float(max(w, h)) * 0.12
    dz_dy, dz_dx = np.gradient(unclamped)
    nx = -(dz_dx * grad_scale)
    ny = -(dz_dy * grad_scale)
    nz = np.ones_like(unclamped, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    normals_rgb = np.clip(
        np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1),
        0.0,
        1.0,
    ).astype(np.float32)
    write_exr_rgb(normals_exr, normals_rgb)

    return depth_exr, normals_exr

def main() -> None:
    parser = argparse.ArgumentParser(description="Offline zero-shot detection crop + 32-bit EXR depth and normal maps")
    parser.add_argument("image", type=Path, help="Input image or pre-cropped image")
    parser.add_argument("--detect", type=str, default=None, help="Zero-shot prompt (single label or dot-separated sub-parts)")
    parser.add_argument("--padding", type=float, default=0.08, help="Bounding box padding ratio when --detect is used")
    parser.add_argument("--max-area", type=float, default=0.85, help="Maximum bounding box area ratio (0.0-1.0)")
    parser.add_argument("--min-size", type=int, default=256, help="Minimum crop width and height in pixels")
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Output directory")
    parser.add_argument("--prefix", type=str, default=None, help="Output filename prefix")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    prefix = args.prefix or (stem[:-5] if stem.endswith("_crop") else stem)

    target_crop = (
        detect_and_crop(args.image, args.detect, args.padding, args.max_area, args.min_size, args.out_dir, prefix)
        if args.detect
        else args.image
    )
    depth_path, normals_path = estimate_depth_and_normals(target_crop, args.out_dir, prefix)
    print(f"Exported {depth_path} and {normals_path} from {target_crop}")

if __name__ == "__main__":
    main()

