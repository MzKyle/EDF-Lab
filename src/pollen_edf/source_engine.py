"""Shared Lab adapter for the experimental V1.3 CPU process."""

from dataclasses import dataclass, fields, replace
import os
from pathlib import Path
from typing import ClassVar

import yaml

from .engine import FusionRequest, FusionResult, _probe
from .images import png_info, sha256
from .native_engine import NATIVE_MAPS, NativeEngine, NativeOptions, native_helicon_fallback
from .records import read_json
from .structure_engine import STRUCTURE_MAPS, StructureCapabilities

SOURCE_BACKEND = "pollen-source"
SOURCE_PRESET = "PollenEDF-Source-V1.3"
SOURCE_PRESETS = {SOURCE_PRESET: {}}
SOURCE_GRID = 16
PACKED_MAPS = tuple(f"v13-{band}-{data}.png" for band in ("high", "mid") for data in ("raw", "layers", "weights"))
GRID_MAPS = ("v13-confidence.png", "v13-phase-risk.png", "v13-endpoint.png")
PHASE_MAPS = ("v13-phase-layer.png", "v13-phase-weight.png")


@dataclass(frozen=True)
class SourceOptions(NativeOptions):
    top_k: int = 5
    power: int = 4
    expanded: bool = True
    adaptive: bool = True
    independent: bool = True
    small: bool = True
    guard: bool = True
    verify_bands: bool = False
    recover_phase: bool = False

    def validate(self, count: int) -> None:
        super().validate(count)
        if type(self.top_k) is not int or self.top_k not in (3, 5, 7, 9):
            raise ValueError("top_k 必须为 3、5、7 或 9。")
        if type(self.power) is not int or self.power not in (1, 2, 4, 6, 8):
            raise ValueError("power 必须为 1、2、4、6 或 8。")
        for name in ("expanded", "adaptive", "independent", "small", "guard", "verify_bands", "recover_phase"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} 必须为布尔值。")

    def request_header(self, output: Path) -> list[str]:
        flags = (self.expanded, self.adaptive, self.independent, self.small, self.guard)
        protocol = "POLLEN_SOURCE_V13"
        if self.verify_bands or self.recover_phase:
            protocol = "POLLEN_SOURCE_V13_R2"
            flags = (*flags, self.verify_bands, self.recover_phase)
        return [protocol, *super().request_header(output)[1:], str(self.top_k), str(self.power),
                *(str(int(value)) for value in flags)]

    def output_names(self) -> tuple[str, ...]:
        maps = (*NATIVE_MAPS, *STRUCTURE_MAPS, "v13-repair.png", *PACKED_MAPS, *GRID_MAPS) if self.intermediate else ()
        if self.intermediate and self.recover_phase:
            maps = (*maps, *PHASE_MAPS)
        return ("fused.png", *maps, "stages.json")


def source_config(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"无法读取 V1.3 配置 ({error})") from error
    if not isinstance(data, dict) or data.keys() - {item.name for item in fields(SourceOptions)}:
        raise ValueError("V1.3 YAML 须为已知运行参数的映射。")
    SourceOptions(**data).validate(2)
    return data


@dataclass(frozen=True)
class SourceCapabilities(StructureCapabilities):
    backend: ClassVar[str] = SOURCE_BACKEND


class SourceEngine(NativeEngine):
    options_type = SourceOptions

    def __init__(self, executable: Path | None = None, *, helicon_fallback: Path | None = None):
        build = Path(__file__).resolve().parents[2] / "build"
        default = build / "pollen-native/engine/bin/pollen-edf-source.exe"
        if not default.is_file():
            default = build / "source-v13/bin/pollen-edf-source.exe"
        super().__init__(executable or Path(os.environ.get("POLLEN_EDF_SOURCE_EXE", default)))
        self.helicon_fallback = helicon_fallback

    def validate_environment(self) -> SourceCapabilities:
        if os.name != "nt" or not self.executable.is_file():
            raise ValueError(f"请构建 pollen-edf-source 或设置 POLLEN_EDF_SOURCE_EXE ({self.executable})")
        code, version = _probe(self.executable, "--version")
        help_code, help_text = _probe(self.executable, "--help")
        if code or help_code or not version.startswith("PollenEDF-Source 1.3.") or "POLLEN_SOURCE_V13" not in help_text:
            raise ValueError("V1.3 原生进程版本或请求格式不兼容。")
        self._capabilities = SourceCapabilities(version.strip(), str(self.executable), sha256(self.executable), help_text)
        return self._capabilities

    @staticmethod
    def _verify_files(path: Path, names: tuple[str, ...]) -> dict:
        small = (*PACKED_MAPS, *GRID_MAPS, *PHASE_MAPS)
        files = NativeEngine._verify_files(path, tuple(name for name in names if name not in small))
        stage = read_json(path / "stages.json").get("source_guided", {})
        count = stage.get("top_k")
        if stage.get("grid_spacing") != SOURCE_GRID or count not in (3, 5, 7, 9):
            raise ValueError("V1.3 诊断网格记录无效。")
        def grid_size(key):
            return (files["fused.png"][key] + SOURCE_GRID - 1) // SOURCE_GRID
        for name in names:
            if name not in small:
                continue
            image = png_info(path / name)
            expected_height = grid_size("height") * (count if name in PACKED_MAPS else 1)
            if image["width"] != grid_size("width") or image["height"] != expected_height:
                raise ValueError(f"{name} 的诊断网格尺寸无效。")
            files[name] = image
        return files

    def _fuse(self, request: FusionRequest) -> FusionResult:
        result = native_helicon_fallback(request, super()._fuse(request), self.helicon_fallback, "source-v13-fallback")
        if result.output and "focus-index.png" in result.files:
            return replace(result, depth=result.output.with_name("focus-index.png"),
                           confidence=result.output.with_name("focus-confidence.png"))
        return result
