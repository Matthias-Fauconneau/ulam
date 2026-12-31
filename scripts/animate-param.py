#!/usr/bin/env python3
"""Render a parameter sweep of any `.ulam` model into an MP4 or GIF animation.

Example:
    ./scripts/animate-param.py examples/origami_canard_a4.ulam \
        --param fold --start 0.0 --end 1.0 --frames 48 --fps 24 \
        --view 35,28 --size 800x600 --ping-pong --hold-start 8 --hold-end 12 \
        -o examples/origami_canard_a4_fold.mp4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def resolve_binary(name: str, repo_root: Path) -> str:
    """Prefer freshly built target/release binaries for `ulam` and `viewer`, then PATH, then ~/.cargo/bin."""
    if name == "ulam":
        release_bin = repo_root / "target" / "release" / "ulam"
        if release_bin.is_file() and os.access(release_bin, os.X_OK):
            return str(release_bin)
    if name == "viewer":
        release_bin = repo_root / "viewer" / "target" / "release" / "viewer"
        if release_bin.is_file() and os.access(release_bin, os.X_OK):
            return str(release_bin)
    found = shutil.which(name)
    if found:
        return found
    cargo_bin = Path.home() / ".cargo" / "bin" / name
    if cargo_bin.is_file() and os.access(cargo_bin, os.X_OK):
        return str(cargo_bin)
    raise FileNotFoundError(f"Could not find executable '{name}'")


def apply_easing(t: float, easing: str) -> float:
    t = max(0.0, min(1.0, t))
    if easing == "smoothstep":
        return t * t * (3.0 - 2.0 * t)
    if easing == "sine":
        return 0.5 - 0.5 * math.cos(math.pi * t)
    return t


def build_frame_values(
    start: float,
    end: float,
    frames: int,
    easing: str,
    hold_start: int,
    hold_end: int,
    ping_pong: bool,
) -> list[float]:
    if frames < 2:
        raise ValueError("--frames must be at least 2")
    forward = [
        start + (end - start) * apply_easing(i / (frames - 1), easing)
        for i in range(frames)
    ]
    values = [start] * max(0, hold_start) + forward + [end] * max(0, hold_end)
    if ping_pong:
        values += list(reversed(forward[:-1])) + [start] * max(0, hold_start)
    return values


def compile_single_frame(
    index: int,
    value: float,
    model_path: Path,
    param_name: str,
    ulam_bin: str,
    work_dir: Path,
    extra_args: list[str],
) -> tuple[int, Path]:
    glb_path = work_dir / f"frame_{index:04d}.glb"

    env = os.environ.copy()
    ulam_dir = str(Path(ulam_bin).parent)
    env["PATH"] = f"{ulam_dir}:{env.get('PATH', '')}"

    if os.access(model_path, os.X_OK):
        compile_cmd = [
            str(model_path),
            f"--{param_name}",
            f"{value:.6f}",
            *extra_args,
            "-o",
            str(glb_path),
        ]
    else:
        compile_cmd = [
            ulam_bin,
            str(model_path),
            f"--{param_name}",
            f"{value:.6f}",
            *extra_args,
            "-o",
            str(glb_path),
        ]

    subprocess.run(compile_cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return index, glb_path


def render_frames_with_worker(
    glb_paths: list[tuple[int, Path]],
    viewer_bin: str,
    work_dir: Path,
    view: str,
    size: str,
    target: str | None,
    zoom: float | None,
    ortho: bool,
    background: str,
) -> dict[int, Path]:
    """Render all frames through a single persistent `viewer --worker` process."""
    import json

    proc = subprocess.Popen(
        [viewer_bin, "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    rendered: dict[int, Path] = {}
    try:
        total = len(glb_paths)
        for done, (idx, glb_path) in enumerate(glb_paths, start=1):
            png_path = work_dir / f"frame_{idx:04d}.png"
            batch = [
                str(glb_path),
                "--headless",
                "--view",
                view,
                "--size",
                size,
                "--background",
                background,
                "--overwrite",
                "-o",
                str(png_path),
            ]
            if target is not None:
                batch.extend(["--target", target])
            if zoom is not None:
                batch.extend(["--zoom", f"{zoom:.6f}"])
            if ortho:
                batch.append("--ortho")

            proc.stdin.write(json.dumps({"batches": [batch]}) + "\n")
            proc.stdin.flush()
            resp_line = proc.stdout.readline()
            if not resp_line:
                stderr_text = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"viewer --worker exited unexpectedly: {stderr_text}")
            resp = json.loads(resp_line)
            if not resp.get("ok"):
                raise RuntimeError(f"viewer --worker error: {resp.get('error', resp)}")
            rendered[idx] = png_path
            if done == total or done % 10 == 0:
                print(f"  rendered {done}/{total}")

        proc.stdin.write(json.dumps({"quit": True}) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return rendered


def encode_video(frame_paths: list[Path], output_path: Path, fps: int, ffmpeg_bin: str, work_dir: Path) -> None:
    list_file = work_dir / "frames.txt"
    frame_duration = 1.0 / fps
    with list_file.open("w", encoding="utf-8") as handle:
        for path in frame_paths:
            handle.write(f"file '{path}'\n")
            handle.write(f"duration {frame_duration:.6f}\n")
        # Repeat last frame so ffmpeg concat demuxer keeps its full duration.
        handle.write(f"file '{frame_paths[-1]}'\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".gif":
        from PIL import Image

        duration_ms = max(10, round(1000.0 / fps))
        pil_frames = []
        for path in frame_paths:
            with Image.open(path) as img:
                pil_frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))
        pil_frames[0].save(
            output_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
    else:
        encoders_out = subprocess.run(
            [ffmpeg_bin, "-encoders"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ).stdout
        if "libx264" in encoders_out:
            codec_args = ["-c:v", "libx264", "-crf", "20"]
        else:
            codec_args = ["-c:v", "mpeg4", "-q:v", "4"]
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-vf",
                f"fps={fps},pad=ceil(iw/2)*2:ceil(ih/2)*2",
                *codec_args,
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Animate a numeric parameter of a `.ulam` model.")
    parser.add_argument("model", help="Path to the .ulam model file")
    parser.add_argument("--param", required=True, help="CLI parameter name to animate (e.g. fold)")
    parser.add_argument("--start", type=float, default=0.0, help="Starting parameter value (default: 0.0)")
    parser.add_argument("--end", type=float, default=1.0, help="Ending parameter value (default: 1.0)")
    parser.add_argument("--frames", type=int, default=48, help="Number of transition frames (default: 48)")
    parser.add_argument("--fps", type=int, default=24, help="Output frame rate (default: 24)")
    parser.add_argument("--view", default="35,24", help="Viewer camera angle (default: 35,24)")
    parser.add_argument("--size", default="800x600", help="Render size WIDTHxHEIGHT (default: 800x600)")
    parser.add_argument("--target", default=None, help="Optional fixed camera target X,Y,Z")
    parser.add_argument("--zoom", type=float, default=None, help="Optional fixed camera zoom")
    parser.add_argument("--ortho", action="store_true", help="Render with orthographic projection")
    parser.add_argument("--background", default="#FFFFFF", help="Solid background color for transparent renders (default: #FFFFFF)")
    parser.add_argument("--easing", choices=("linear", "smoothstep", "sine"), default="smoothstep")
    parser.add_argument("--hold-start", type=int, default=0, help="Extra frames held at --start")
    parser.add_argument("--hold-end", type=int, default=0, help="Extra frames held at --end")
    parser.add_argument("--ping-pong", action="store_true", help="Append reverse sweep back to --start")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="Parallel worker count")
    parser.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded to the .ulam model")
    parser.add_argument("--keep-frames", action="store_true", help="Preserve intermediate GLB/PNG frames")
    parser.add_argument("-o", "--output", required=True, help="Output animation file (.mp4 or .gif)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    model_path = Path(args.model).resolve()
    output_path = Path(args.output).resolve()

    if not model_path.is_file():
        print(f"Error: model not found: {model_path}", file=sys.stderr)
        return 1

    ulam_bin = resolve_binary("ulam", repo_root)
    viewer_bin = resolve_binary("viewer", repo_root)
    ffmpeg_bin = resolve_binary("ffmpeg", repo_root)

    values = build_frame_values(
        args.start,
        args.end,
        args.frames,
        args.easing,
        args.hold_start,
        args.hold_end,
        args.ping_pong,
    )

    unique_values = sorted(set(round(v, 6) for v in values))
    print(
        f"Rendering {len(unique_values)} unique states ({len(values)} total frames) "
        f"for {model_path.name} --{args.param} {args.start} -> {args.end}..."
    )

    temp_root = Path(tempfile.mkdtemp(prefix="ulam-animate-"))
    try:
        glb_by_idx: dict[int, Path] = {}
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
            futures = [
                executor.submit(
                    compile_single_frame,
                    idx,
                    val,
                    model_path,
                    args.param,
                    ulam_bin,
                    temp_root,
                    args.extra_arg,
                )
                for idx, val in enumerate(unique_values)
            ]
            done = 0
            for future in as_completed(futures):
                idx, glb_path = future.result()
                glb_by_idx[idx] = glb_path
                done += 1
                if done == len(unique_values) or done % 10 == 0:
                    print(f"  compiled {done}/{len(unique_values)}")

        ordered_glbs = [(idx, glb_by_idx[idx]) for idx in range(len(unique_values))]
        rendered_by_idx = render_frames_with_worker(
            ordered_glbs,
            viewer_bin,
            temp_root,
            args.view,
            args.size,
            args.target,
            args.zoom,
            args.ortho,
            args.background,
        )
        rendered_by_value = {unique_values[idx]: png_path for idx, png_path in rendered_by_idx.items()}

        sequence = [rendered_by_value[round(v, 6)] for v in values]
        encode_video(sequence, output_path, args.fps, ffmpeg_bin, temp_root)
        print(f"Wrote {output_path} ({output_path.stat().st_size} bytes)")
        if args.keep_frames:
            print(f"Kept intermediate frames in {temp_root}")
    finally:
        if not args.keep_frames:
            shutil.rmtree(temp_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
