"""Measure fresh and reused native processes with verified JPEG input and disk output per request."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from time import perf_counter

from native_benchmark import REPRESENTATIVE
from pollen_edf.dataset import load_dataset
from pollen_edf.depthmap_engine import DepthMapEngine, DepthMapOptions
from pollen_edf.experiments import ensure_separate_output
from pollen_edf.images import sha256
from pollen_edf.process_runner import WindowsJob
from pollen_edf.records import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    root = args.study.resolve()
    dataset = load_dataset(args.index.resolve())
    ensure_separate_output(root, dataset)
    lock = read_json(root / "freeze.json")
    directory = root / "sessions"
    directory.mkdir(exist_ok=False)
    exe = DepthMapEngine().executable.with_name("pollen-edf-depthmap-bench.exe")
    rows = []
    for view in REPRESENTATIVE[:2]:
        stack = next(s for s in dataset.stacks if s.id == view)
        for route in ("native", "hybrid"):
            opt = DepthMapOptions(**lock["parameters"][route])
            ref = read_json(root / "regress" / view / route / "rep-1/run.json")
            with ThreadPoolExecutor(1) as reader:
                job = WindowsJob()
                proc = None
                try:
                    for rep in range(3):
                        base = directory / view / route / str(rep + 1)
                        dest = base / "out"
                        dest.mkdir(parents=True)
                        spec = base / "request.txt"
                        spec.write_text(
                            "\n".join(
                                [
                                    *opt.request_header(dest),
                                    *(f"{frame.expected_sha256}\t{frame.path}" for frame in stack.frames),
                                    "",
                                ]
                            ),
                            encoding="utf-8",
                        )
                        start = perf_counter()
                        if proc is None:
                            proc = subprocess.Popen(
                                [str(exe), "--session"],
                                stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW,
                            )
                            job.assign(proc.pid)
                        proc.stdin.write((str(spec) + "\n").encode("utf-8"))
                        proc.stdin.flush()

                        def complete():
                            with (base / "execution.log").open("wb") as log:
                                for line in proc.stdout:
                                    log.write(line)
                                    if line.strip() == b"REQUEST_COMPLETE":
                                        return
                            raise RuntimeError("Benchmark session exited before output completion")

                        reader.submit(complete).result(timeout=120)
                        files = DepthMapEngine._verify_files(dest, opt.output_names())
                        elapsed = perf_counter() - start
                        if files["fused.png"]["sha256"] != ref["sha256"]:
                            raise ValueError("Session output differs from frozen release")
                        stages = read_json(dest / "stages.json")
                        rows.append(
                            dict(
                                view=view,
                                route=route,
                                repeat=rep + 1,
                                process="fresh" if not rep else "reused",
                                frames=len(stack.frames),
                                end_to_end_s=elapsed,
                                compute_s=stages["compute_wall_s"][0],
                                sha256=ref["sha256"],
                                options=ref["options"],
                                stages=stages,
                                pid=proc.pid,
                            )
                        )
                finally:
                    if proc:
                        proc.stdin.close()
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                    job.close()
    write_json(
        directory / "series.json",
        {
            "benchmark_exe_sha256": sha256(exe),
            "release_sha256": lock["engine"],
            "cache": "OS-managed file cache; first request starts process; subsequent requests decode all inputs again",
            "samples": rows,
        },
    )


if __name__ == "__main__":
    main()
