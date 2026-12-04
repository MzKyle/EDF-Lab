"""EDF-Lab adapter for the independent Windows x64 PollenEDF-Native DLL and CLI."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from typing import ClassVar, TYPE_CHECKING

from .dataset import Frame, Stack
from .engine import FusionRequest, FusionResult, _probe
from .images import Cancelled, absolute_path, check_cancel, sha256
from .pollen_engine import PollenEDFEngine
from .process_runner import log_tail, run_process
from .records import read_json

if TYPE_CHECKING:
    from .depthmap_engine import DepthMapCapabilities
    from .structure_engine import StructureCapabilities


NATIVE_PRESET = "PollenEDF-Native"
NATIVE_BACKEND = "pollen-native"
NATIVE_MAPS = ("focus-index.png", "focus-confidence.png", "detail-weight.png", "native-support.png")


@dataclass(frozen=True)
class NativeOptions:
    threads: int = 12
    tile_size: int = 192
    memory_mib: int = 0
    intermediate: bool = False

    def validate(self, count: int) -> None:
        if not 2 <= count <= 65535:
            raise ValueError("PollenEDF-Native 需要 2 至 65535 个焦层。")
        if type(self.threads) is not int or not 1 <= self.threads <= 128:
            raise ValueError("threads 必须是 1 至 128 的整数。")
        if type(self.tile_size) is not int or not 128 <= self.tile_size <= 768 or self.tile_size % 32:
            raise ValueError("tile_size 必须是 128 至 768 中 32 的倍数。")
        if type(self.memory_mib) is not int or not (self.memory_mib == 0 or 160 <= self.memory_mib < 2**44):
            raise ValueError("memory_mib 允许使用 0 自动分配，或至少 160 MiB。")
        if type(self.intermediate) is not bool:
            raise ValueError("intermediate 必须为布尔值。")

    def output_names(self) -> tuple[str, ...]:
        return ("fused.png", *(NATIVE_MAPS if self.intermediate else ()), "stages.json")

    def request_header(self, output: Path) -> list[str]:
        return ["POLLEN_EDF_V1", str(self.threads), str(self.tile_size), str(self.memory_mib * 1024**2),
                str(int(self.intermediate)), str(output)]


@dataclass(frozen=True)
class NativeCapabilities:
    backend: ClassVar[str] = NATIVE_BACKEND
    version: str
    executable: str
    library: str
    exe_sha256: str
    dll_sha256: str
    identity_sha256: str
    help_text: str
    abi: int = 1

    def record(self) -> dict:
        return {"backend": self.backend, **asdict(self)}


class NativeEngine:
    # Reuse the lab's single-view cancellation and artifact verification.
    fuse = PollenEDFEngine.fuse
    cancel = PollenEDFEngine.cancel
    _verify_files = staticmethod(PollenEDFEngine._verify_files)
    options_type = NativeOptions

    def __init__(self, executable: Path | None = None) -> None:
        default = Path(__file__).resolve().parents[2] / "build/pollen-native/engine/bin/pollen-edf-native.exe"
        self.executable = absolute_path(executable or Path(os.environ.get("POLLEN_EDF_NATIVE_EXE", default)))
        self._capabilities: NativeCapabilities | DepthMapCapabilities | StructureCapabilities | None = None
        self._active = None
        self._lock = Lock()

    def validate_environment(self) -> NativeCapabilities | DepthMapCapabilities | StructureCapabilities:
        library = self.executable.with_name("pollen_edf_native.dll")
        if os.name != "nt" or not self.executable.is_file() or not library.is_file():
            raise ValueError("需要 Windows x64 PollenEDF-Native EXE 和同目录 DLL。请检查构建目录或 POLLEN_EDF_NATIVE_EXE。")
        try:
            version_code, version = _probe(self.executable, "--version")
            help_code, help_text = _probe(self.executable, "--help")
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(f"无法探测 PollenEDF-Native ({error})") from error
        lines = version.strip().splitlines()
        if (version_code or len(lines) != 2 or not lines[0].startswith("PollenEDF-Native 1.1.")
                or lines[1] != "ABI 1" or help_code or "--request" not in help_text):
            raise ValueError(f"PollenEDF-Native CLI 或 ABI 版本不兼容 ({version.strip()})。")
        executable_hash, library_hash = sha256(self.executable), sha256(library)
        identity = hashlib.sha256(bytes.fromhex(executable_hash + library_hash)).hexdigest()
        self._capabilities = NativeCapabilities(lines[0], str(self.executable), str(library), executable_hash,
                                                library_hash, identity, help_text)
        return self._capabilities

    def get_capabilities(self) -> NativeCapabilities | DepthMapCapabilities | StructureCapabilities:
        return self._capabilities or self.validate_environment()

    def _fuse(self, request: FusionRequest) -> FusionResult:
        options = request.options
        if type(options) is not self.options_type:
            raise ValueError(f"引擎需要 {self.options_type.__name__}。")
        options.validate(len(request.inputs))
        if not math.isfinite(request.timeout_s) or request.timeout_s <= 0:
            raise ValueError("融合超时必须是正的有限秒数。")
        if request.input_hashes and (len(request.input_hashes) != len(request.inputs)
                or any(not re.fullmatch(r"[A-Fa-f0-9]{64}", value) for value in request.input_hashes)):
            raise ValueError("每张输入须对应一个 SHA-256。")
        if any(path.suffix.lower() not in {".jpg", ".jpeg", ".png"} for path in request.inputs):
            raise ValueError("PollenEDF-Native 支持 JPEG 和 PNG 焦层。")
        paths = [str(absolute_path(path)) for path in request.inputs]
        if any(any(mark in path for mark in ("\t", "\n", "\r", "\0")) for path in paths):
            raise ValueError("Native 请求中的路径不能包含控制字符。")

        caps = self.get_capabilities()
        destination = absolute_path(request.output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        if any(destination.iterdir()):
            raise ValueError(f"融合输出目录必须为空 ({destination})")
        log = destination / "execution.log"
        names = options.output_names()
        command: tuple[str, ...] = ()
        process = None
        files = {}
        try:
            check_cancel(request.cancel)
            with TemporaryDirectory(prefix=".native-", dir=destination) as temporary:
                work = Path(temporary)
                output = work / "output"
                output.mkdir()
                spec = work / "request.txt"
                hashes = request.input_hashes or ("",) * len(paths)
                spec.write_text("\n".join((
                    *options.request_header(output),
                    *(f"{digest}\t{path}" for digest, path in zip(hashes, paths)), "",
                )), encoding="utf-8", newline="\n")
                command = (str(self.executable), "--request", str(spec))
                process = run_process(list(command), cwd=work, log=log, timeout_s=request.timeout_s,
                                      cancel=request.cancel, progress=request.progress, strict_deadline=True)
                status, diagnostic = process.status, process.diagnostic
                if status == "success":
                    check_cancel(request.cancel)
                    files = self._verify_files(output, names)
                    for name in names:
                        check_cancel(request.cancel)
                        (output / name).replace(destination / name)
                elif status == "failed" and (tail := log_tail(log, 4096).strip()):
                    diagnostic = tail.splitlines()[-1]
        except Cancelled as error:
            status, diagnostic = "cancelled", str(error)
        except (OSError, ValueError) as error:
            status, diagnostic = "failed", str(error)
        if status != "success":
            for name in names:
                (destination / name).unlink(missing_ok=True)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(f"\n[PollenEDF-Native] {status} | {diagnostic}\n")
            files = {}
        depth = destination / "depth-index.png" if "depth-index.png" in files else None
        return FusionResult(status, diagnostic, destination / "fused.png" if files else None, depth, log,
                            process.elapsed_s if process else None, process.peak_rss_bytes if process else None,
                            command, caps.version, process.returncode if process else None,
                            "cpu" if process else "unknown", ("Native CPU / OpenCV single-thread operators",) if process else (),
                            files)


def native_helicon_fallback(request: FusionRequest, result: FusionResult, executable: Path | None,
                            stack_id: str) -> FusionResult:
    if (not executable or result.status not in {"failed", "timed_out"} or request.cancel.is_set()
            or not request.input_hashes):
        return result
    from .helicon import helicon_run

    fallback = request.output_dir / "helicon-fallback"
    frames = tuple(Frame(path, i + 1, expected_sha256=digest)
                   for i, (path, digest) in enumerate(zip(request.inputs, request.input_hashes)))
    if request.progress:
        request.progress("Helicon B 8/4 回退，复核源片")
    try:
        helicon_run(executable.resolve(strict=True), Stack(stack_id, frames), fallback, request.cancel)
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
        evidence = {"status": "cancelled" if request.cancel.is_set() else "failed", "diagnostic": str(error)}
    return replace(result, fallback=evidence)
