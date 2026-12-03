"""CPU depth-map worker protocol. Source and candidate indices on disk are one-based."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import os
from pathlib import Path
from typing import ClassVar

import yaml

from .engine import _probe
from .dataset import Frame, Stack
from .images import Cancelled, sha256
from .native_engine import NativeEngine, NativeOptions
from .records import read_json

DEPTH_BACKEND = "pollen-depthmap"
DEPTH_NATIVE = "PollenEDF-DepthMap-Native"
DEPTH_HYBRID = "PollenEDF-DepthMap-Hybrid"
DEPTH_PRESETS = {DEPTH_NATIVE: {"method": "DM04"}, DEPTH_HYBRID: {"method": "DH02"}}
SCORERS = ("ml", "sml", "tenengrad", "dog", "variance", "multiscale", "noise")
REFINEMENTS = ("none", "median", "confidence", "guided", "edge", "candidate")
METHODS = ("DM01", "DM02", "DM03", "DM04", "DM05", "DM06", "DH01", "DH02")


@dataclass(frozen=True)
class DepthMapOptions(NativeOptions):
    method: str = "DM04"
    scorer: str = "noise"
    refinement: str = "guided"
    top_k: int = 3
    window: int = 13
    axial: int = 3
    risk_percent: int = 65
    compute_repeats: int = 1

    def validate(self, count: int) -> None:
        super().validate(count)
        if self.method not in METHODS or self.scorer not in SCORERS or self.refinement not in REFINEMENTS:
            raise ValueError("未知深度图融合方法、评分算子或深度优化方法。")
        if any(
            type(value) is not int
            for value in (self.top_k, self.window, self.axial, self.risk_percent, self.compute_repeats)
        ):
            raise ValueError("深度图数值参数需要整数。")
        if self.top_k not in (1, 2, 3, 5) or self.axial not in (1, 3, 5):
            raise ValueError("Top-K 支持 1、2、3、5，轴向窗口支持 1、3、5。")
        if not 1 <= self.window <= 31 or self.window % 2 != 1:
            raise ValueError("空间窗口须为 1 至 31 的奇数。")
        if not 0 <= self.risk_percent <= 100 or not 1 <= self.compute_repeats <= 20:
            raise ValueError("风险阈值为 0–100，纯计算重复次数为 1–20。")

    def request_header(self, output: Path) -> list[str]:
        header = super().request_header(output)
        return [
            "POLLEN_DEPTHMAP_V1",
            *header[1:],
            self.method,
            self.scorer,
            self.refinement,
            *map(str, (self.top_k, self.window, self.axial, self.risk_percent, self.compute_repeats)),
        ]

    def output_names(self) -> tuple[str, ...]:
        names = ["fused.png"]
        if self.intermediate:
            names.extend(
                f"{name}.png"
                for name in (
                    "raw-best",
                    "depth-index",
                    "confidence",
                    "competitor",
                    "competition",
                    "peak-width",
                    "discontinuity",
                    "switched",
                    "complex",
                )
            )
            names.extend(f"retained-{i + 1}.png" for i in range(self.top_k))
            for i in range(3 if self.method == "DM03" else self.top_k):
                names.extend(f"{name}-{i + 1}.png" for name in ("source", "score", "weight"))
        return (*names, "stages.json")


def depth_config(path: Path) -> dict:
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"无法读取深度图配置 ({error})") from error
    if not isinstance(values, dict) or values.keys() - {f.name for f in fields(DepthMapOptions)}:
        raise ValueError("深度图 YAML 须为已知运行参数的映射。")
    DepthMapOptions(**values).validate(2)
    return values


@dataclass(frozen=True)
class DepthMapCapabilities:
    backend: ClassVar[str] = DEPTH_BACKEND
    version: str
    executable: str
    identity_sha256: str
    help_text: str

    def record(self):
        return {"backend": self.backend, **asdict(self)}


class DepthMapEngine(NativeEngine):
    options_type = DepthMapOptions

    def __init__(self, executable: Path | None = None, *, helicon_fallback: Path | None = None):
        default = (
            Path(__file__).resolve().parents[2] / "build/pollen-native/engine/bin/pollen-edf-depthmap.exe"
        )
        super().__init__(executable or Path(os.environ.get("POLLEN_EDF_DEPTHMAP_EXE", default)))
        self.helicon_fallback = helicon_fallback

    def _fuse(self, request):
        result = super()._fuse(request)
        if (
            not self.helicon_fallback
            or result.status not in {"failed", "timed_out"}
            or request.cancel.is_set()
            or not request.input_hashes
        ):
            return result
        from .helicon import helicon_run

        fallback = request.output_dir / "helicon-fallback"
        frames = tuple(
            Frame(path, i + 1, expected_sha256=digest)
            for i, (path, digest) in enumerate(zip(request.inputs, request.input_hashes))
        )
        if request.progress:
            request.progress("Helicon B 8/4 回退，复核源片")
        try:
            helicon_run(
                self.helicon_fallback.resolve(strict=True),
                Stack("depthmap-fallback", frames),
                fallback,
                request.cancel,
            )
            record = read_json(fallback / "run.json")
            evidence = {
                "status": "success",
                "engine": record["version"],
                "settings": record["settings"],
                "output": "helicon-fallback/fused.png",
                "sha256": record["png"]["sha256"],
                "record": "helicon-fallback/run.json",
                "elapsed_s": record["elapsed_s"],
            }
        except (OSError, ValueError, RuntimeError, Cancelled) as error:
            evidence = {
                "status": "cancelled" if request.cancel.is_set() else "failed",
                "diagnostic": str(error),
            }
        return replace(result, fallback=evidence)

    def validate_environment(self) -> DepthMapCapabilities:
        if not self.executable.is_file():
            raise ValueError(
                f"请先构建 pollen-edf-depthmap 或设置 POLLEN_EDF_DEPTHMAP_EXE ({self.executable})"
            )
        code, version = _probe(self.executable, "--version")
        help_code, help_text = _probe(self.executable, "--help")
        if (
            code
            or help_code
            or not version.startswith("PollenEDF-DepthMap 1.1.")
            or "POLLEN_DEPTHMAP_V1" not in help_text
        ):
            raise ValueError("不兼容的深度图原生引擎。")
        self._capabilities = DepthMapCapabilities(
            version.strip(), str(self.executable), sha256(self.executable), help_text
        )
        return self._capabilities
