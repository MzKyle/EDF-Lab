"""Verified, ordered Helicon Focus 8 reference runs for the lab and research tools."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
from threading import Event

import cv2
from PIL import Image

from .images import check_cancel, image_format, png_info, read_image, sha256
from .process_runner import run_process
from .records import read_json, timestamp, write_json


def write_png(path: Path, image) -> dict:
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    path.write_bytes(data.tobytes())
    return png_info(path)


def helicon_run(exe: Path, stack, output: Path, cancel: Event, *, method: str = "B",
                radius: int = 8, smoothing: int = 4) -> None:
    method_index = {"A": 0, "B": 1, "C": 2}[method]
    settings = f"Method {method} / radius {radius} / smoothing {smoothing} / TIFF compression 1"
    existing = output / "run.json"
    if existing.exists():
        previous = read_json(existing)
        if (previous["status"] == "success" and "png" in previous and previous["exe_sha256"] == sha256(exe)
                and previous.get("settings") == settings
                and previous["png"]["sha256"] == sha256(output / "fused.png")
                and previous["tiff_sha256"] == sha256(output / "ordered.tiff")
                and all(sha256(frame.path) == row["sha256"] for frame, row in zip(stack.frames, previous["inputs"]))
                and len(previous["inputs"]) == len(stack.frames)):
            print(f"{stack.id} · existing Helicon verified", flush=True)
            return
        if previous["status"] == "success" and "png" in previous:
            raise ValueError(f"Existing Helicon record differs: {existing}")
        history = output / f"retry-{len(list(output.glob('retry-*'))) + 1:03d}"
        history.mkdir()
        for name in ("run.json", "execution.log", "application.log", "ordered.tiff", "fused.png"):
            evidence = output / name
            if evidence.is_file():
                evidence.replace(history / name)
    output.mkdir(parents=True, exist_ok=True)
    run = {"view": stack.id, "version": "Helicon Focus 8.1.0 x64", "exe": str(exe), "started_at": timestamp(),
           "exe_sha256": sha256(exe), "settings": settings}
    with tempfile.TemporaryDirectory(prefix="pollen-v02-helicon-") as folder:
        work = Path(folder)
        staged, inputs = [], []
        for i, frame in enumerate(stack.frames):
            check_cancel(cancel)
            data = frame.path.read_bytes()
            if image_format(data) != "JPEG" or data.rfind(b"\xff\xd9") < 2:
                raise ValueError(f"Invalid JPEG {frame.path}")
            staged_file = work / f"frame_{i:04}.jpg"
            staged_file.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            if frame.expected_sha256 and frame.expected_sha256 != digest:
                raise ValueError(f"Original image differs from the indexed Helicon stack: {frame.path}")
            staged.append(str(staged_file))
            inputs.append({"path": str(frame.path), "sn": frame.z, "sha256": digest})
        listing = work / "inputs.txt"
        listing.write_text("\n".join(staged) + "\n", encoding="utf-8")
        tiff = work / "ordered.tiff"
        command = [str(exe), "-silent", f"-mp:{method_index}", f"-rp:{radius}", f"-sp:{smoothing}",
                   "-tif:u", "-i", str(listing), f"-save:{tiff}"]
        result = run_process(command, cwd=work, log=output / "execution.log", timeout_s=180.0, cancel=cancel)
        run.update(status=result.status, exit_code=result.returncode, elapsed_s=result.elapsed_s,
                   peak_rss_bytes=result.peak_rss_bytes, inputs=inputs, command=command)
        write_json(existing, run)
        if result.status != "success":
            raise RuntimeError(f"{stack.id} Helicon {result.status}: {result.diagnostic}")
        with tiff.open("rb") as header, Image.open(tiff) as image:
            if image_format(header.read(16)) != "TIFF" or image.tag_v2[259] != 1:
                raise ValueError(f"Helicon did not write a lossless uncompressed TIFF ({stack.id})")
        log = (output / "execution.log").read_text(encoding="utf-8", errors="replace")
        app_log = Path(os.environ["LOCALAPPDATA"]) / "HeliconFocus" / "HeliconFocus.log"
        if app_log.is_file():
            recorded = app_log.read_text(encoding="utf-8", errors="replace")
            if work.name in recorded:
                verified = [line for line in recorded.splitlines()
                            if re.search(r"Helicon Focus 8\.1\.0|OpenCL|Processing source|ordered\.tiff", line)
                            and not re.search(r"activation|serial key|email|password", line, re.I)]
                (output / "application.log").write_text("\n".join(verified) + "\n", encoding="utf-8")
                log = "\n".join(verified)
        if "8.1.0" not in log or "OpenCL device not selected" not in log:
            raise ValueError(f"Expected Helicon version/CPU evidence missing in {output}")
        processed = [int(index) for index in re.findall(r"Processing source .*?frame_(\d+)\.jpg", log)]
        if processed[:len(stack.frames)] != list(range(len(stack.frames))):
            raise ValueError(f"Helicon processing order differs for {stack.id}")
        run["tiff_sha256"] = sha256(tiff)
        run["tiff_compression"] = 1
        shutil.copyfile(tiff, output / "ordered.tiff")
        run["png"] = write_png(output / "fused.png", read_image(output / "ordered.tiff"))
        run["finished_at"] = timestamp()
        write_json(existing, run)
    print(f"{stack.id} · Helicon {method} · {run['elapsed_s']:.2f} s", flush=True)
