"""Experimental CPU structure-preserving worker and request protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import os
from pathlib import Path
from typing import ClassVar

import yaml

from .engine import FusionRequest, FusionResult, _probe
from .images import sha256
from .native_engine import NATIVE_MAPS, NativeEngine, NativeOptions, native_helicon_fallback

STRUCTURE_BACKEND = "pollen-structure"
STRUCTURE_PRESET = "PollenEDF-Structure-V1.2"
STRUCTURE_PRESETS = {STRUCTURE_PRESET: {}}
METHODS = ("detail", "bands", "phase-fine", "phase", "phase-soft")
STRUCTURE_MAPS = tuple(f"structure-{name}.png" for name in (
    "conventional", "high-source", "mid-source", "bright-source", "dark-source", "endpoint", "risk",
    "high-weight", "mid-weight", "low-weight",
))


@dataclass(frozen=True)
class StructureOptions(NativeOptions):
    method: str = "phase"

    def validate(self, count: int) -> None:
        super().validate(count)
        if self.method not in METHODS:
            raise ValueError("未知的 V1.2 结构融合方案。")

    def request_header(self, output: Path) -> list[str]:
        return ["POLLEN_STRUCTURE_V12", *super().request_header(output)[1:], self.method]

    def output_names(self) -> tuple[str, ...]:
        maps = (*NATIVE_MAPS, *STRUCTURE_MAPS) if self.intermediate else ()
        return ("fused.png", *maps, "stages.json")


def structure_config(path: Path) -> dict:
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"无法读取 V1.2 结构融合配置 ({error})") from error
    if not isinstance(values, dict) or values.keys() - {f.name for f in fields(StructureOptions)}:
        raise ValueError("V1.2 YAML 须为已知运行参数的映射。")
    StructureOptions(**values).validate(2)
    return values


@dataclass(frozen=True)
class StructureCapabilities:
    backend: ClassVar[str] = STRUCTURE_BACKEND
    version: str
    executable: str
    identity_sha256: str
    help_text: str

    def record(self) -> dict:
        return {"backend": self.backend, **asdict(self)}


class StructureEngine(NativeEngine):
    options_type = StructureOptions

    def __init__(self, executable: Path | None = None, *, helicon_fallback: Path | None = None):
        default = Path(__file__).resolve().parents[2] / "build/pollen-native/engine/bin/pollen-edf-structure.exe"
        super().__init__(executable or Path(os.environ.get("POLLEN_EDF_STRUCTURE_EXE", default)))
        self.helicon_fallback = helicon_fallback

    def validate_environment(self) -> StructureCapabilities:
        if os.name != "nt" or not self.executable.is_file():
            raise ValueError(f"请先构建 pollen-edf-structure 或设置 POLLEN_EDF_STRUCTURE_EXE ({self.executable})")
        code, version = _probe(self.executable, "--version")
        help_code, help_text = _probe(self.executable, "--help")
        if (code or help_code or not version.startswith("PollenEDF-Structure 1.2.")
                or "POLLEN_STRUCTURE_V12" not in help_text):
            raise ValueError("不兼容的 V1.2 原生引擎。")
        self._capabilities = StructureCapabilities(
            version.strip(), str(self.executable), sha256(self.executable), help_text,
        )
        return self._capabilities

    def _fuse(self, request: FusionRequest) -> FusionResult:
        result = native_helicon_fallback(request, super()._fuse(request), self.helicon_fallback, "structure-fallback")
        if result.output and "focus-index.png" in result.files:
            return replace(result, depth=result.output.with_name("focus-index.png"),
                           confidence=result.output.with_name("focus-confidence.png"))
        return result
