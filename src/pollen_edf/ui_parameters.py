from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QVBoxLayout, QWidget)

from .engine import EngineCapabilities, EngineOptions
from .experiments import NATIVE_PRESETS, POLLEN_PRESETS, PRESETS, trials_for
from .native_engine import NATIVE_PRESET, NativeOptions
from .depthmap_engine import DEPTH_PRESETS, DepthMapOptions, depth_config
from .pollen_algorithm import PollenEDFOptions
from .rc_engine import RC_PRESET, load_rc_config
from .source_engine import SOURCE_PRESETS, SourceOptions, source_config
from .sampling import SampleSpec
from .structure_engine import STRUCTURE_PRESETS, StructureOptions, structure_config


NATIVE_CONFIGS = {**dict.fromkeys(DEPTH_PRESETS, depth_config), **dict.fromkeys(STRUCTURE_PRESETS, structure_config),
                  **dict.fromkeys(SOURCE_PRESETS, source_config)}


def combo(options: list[tuple[str, object]]) -> QComboBox:
    widget = QComboBox()
    for label, data in options:
        widget.addItem(label, data)
    return widget


class Parameters(QWidget):
    def __init__(self, timeout_s: float, parent=None):
        super().__init__(parent)
        self.capabilities: EngineCapabilities | None = None
        self.preset = combo([(key, key) for key in (*PRESETS, *POLLEN_PRESETS, *NATIVE_PRESETS, *NATIVE_CONFIGS)])
        self.alignment = combo([("相邻帧", "default"), ("全局参考帧", "global"), ("关闭", "none")])
        self.crop = combo([("自动裁剪", "auto"), ("保留输入大小", "keep-size"), ("保留外推边界", "none")])
        self.acceleration = combo([("引擎默认", "auto"), ("强制 CPU", "cpu"), ("请求 OpenCL", "opencl")])
        self.consistency = combo([("引擎默认 (2)", None), ("0 · 关闭", 0), ("1 · 中", 1), ("2 · 高", 2)])
        self.whitebalance = QCheckBox("白平衡")
        self.contrast = QCheckBox("曝光与对比度")
        self.transform = QCheckBox("几何变换")
        self.full_resolution_align = QCheckBox("全分辨率配准")
        self.depth = QCheckBox("输出焦层图")
        self.intermediate = QCheckBox("保留中间结果")
        self.denoise = self._entry("默认 1.0")
        self.threads = self._entry("默认 CPU 数 + 1")
        self.batch_size = self._entry("默认 8")
        self.reference = self._entry("默认中间层，索引从 0 开始")
        self.timeout = QLineEdit(f"{timeout_s:g}")
        self.rc_config = self._entry("使用冻结预设")
        rc_browse = QPushButton("选择 YAML")
        rc_browse.clicked.connect(self._browse_rc_config)
        self.rc_row = self._pair(self.rc_config, rc_browse)
        self.rc_label = QLabel("RC 参数")
        self._config_preset = None
        self._config_paths = {}
        self.sample_mode = combo([("全部焦层", "all"), ("间隔抽取", "stride"), ("连续范围", "range"),
                                  ("指定编号", "list"), ("目标层数", "uniform")])
        self.sample_values = self._entry("")
        self.endpoints = QCheckBox("保留源焦栈首尾")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 6, 9, 8)
        layout.setSpacing(10)
        algorithms, form = self._group("算法参数")
        for label, field in (("预设", self.preset), ("配准", self.alignment), ("裁剪", self.crop),
                             ("一致性过滤", self.consistency), ("小波降噪", self.denoise), ("参考层索引", self.reference)):
            form.addRow(label, field)
        form.addRow(self._pair(self.transform, self.full_resolution_align))
        form.addRow(self._pair(self.whitebalance, self.contrast))
        form.addRow(self._pair(self.depth, self.intermediate))
        form.addRow(self.rc_label, self.rc_row)
        layout.addWidget(algorithms)
        resources, form = self._group("运行资源")
        for label, field in (("计算模式", self.acceleration), ("线程数", self.threads),
                             ("合并批次", self.batch_size), ("超时 (s)", self.timeout)):
            form.addRow(label, field)
        layout.addWidget(resources)
        sampling, form = self._group("焦层选择")
        form.addRow("抽层策略", self.sample_mode)
        self.sample_label = QLabel()
        form.addRow(self.sample_label, self.sample_values)
        form.addRow(self.endpoints)
        layout.addWidget(sampling)
        layout.addStretch()

        self.preset.currentIndexChanged.connect(self._apply_preset)
        self.rc_config.textChanged.connect(self._load_depth_controls)
        self.alignment.currentIndexChanged.connect(self._align_fields)
        self.transform.toggled.connect(self._align_fields)
        self.sample_mode.currentIndexChanged.connect(self._sample_fields)
        self._apply_preset()
        self._sample_fields()

    @staticmethod
    def _entry(placeholder: str) -> QLineEdit:
        widget = QLineEdit()
        widget.setPlaceholderText(placeholder)
        widget.setToolTip(placeholder)
        return widget

    @staticmethod
    def _group(title: str) -> tuple[QGroupBox, QFormLayout]:
        group = QGroupBox(title)
        form = QFormLayout(group)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(6)
        return group, form

    @staticmethod
    def _pair(first: QWidget, second: QWidget) -> QWidget:
        parent = QWidget()
        layout = QHBoxLayout(parent)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(first)
        layout.addWidget(second)
        layout.addStretch()
        return parent

    def set_capabilities(self, capabilities: EngineCapabilities | None) -> None:
        self.capabilities = capabilities
        for index, key in enumerate(PRESETS):
            item = self.preset.model().item(index)
            try:
                if capabilities:
                    trials_for([key])[0].options.arguments(2, capabilities)
            except ValueError as error:
                item.setEnabled(False)
                item.setToolTip(str(error))
            else:
                item.setEnabled(True)
                item.setToolTip("")
        opencl = self.acceleration.model().item(2)
        opencl.setEnabled(bool(capabilities and capabilities.opencl_built))
        opencl.setToolTip("需要引擎 OpenCV 构建及可用设备。")
        if not opencl.isEnabled() and self.acceleration.currentData() == "opencl":
            self.acceleration.setCurrentIndex(0)

    def _apply_preset(self) -> None:
        name = self.preset.currentData()
        if self._config_preset:
            self._config_paths[self._config_preset] = self.rc_config.text()
        self._config_preset = name if name == RC_PRESET or name in NATIVE_CONFIGS else None
        self.rc_row.setVisible(self._config_preset is not None)
        self.rc_label.setVisible(self._config_preset is not None)
        labels = {**dict.fromkeys(DEPTH_PRESETS, "深度图参数"), **dict.fromkeys(STRUCTURE_PRESETS, "V1.2 实验参数"),
                  **dict.fromkeys(SOURCE_PRESETS, "V1.3 实验参数")}
        self.rc_label.setText(labels.get(name, "RC 参数"))
        pollen = self.is_pollen()
        base = EngineOptions(**PRESETS.get(name, {}))
        selected = trials_for([name])[0].options
        self.depth.setEnabled(name != NATIVE_PRESET and name not in NATIVE_CONFIGS)
        for name in ("alignment", "crop", "acceleration", "consistency"):
            widget = getattr(self, name)
            widget.setCurrentIndex(widget.findData(getattr(base, name)))
        for name in ("transform", "full_resolution_align", "whitebalance", "contrast"):
            getattr(self, name).setChecked(getattr(base, name))
        for name in ("depth", "intermediate"):
            getattr(self, name).setChecked(getattr(selected, name, False))
        for name in ("denoise", "batch_size", "reference"):
            value = getattr(base, name)
            getattr(self, name).setText("" if value is None else f"{value:g}")
        self.threads.setText("" if selected.threads is None else str(selected.threads))
        self.rc_config.setText(self._config_paths.get(self._config_preset, ""))
        self._load_depth_controls(self.rc_config.text())
        for name in ("alignment", "crop", "acceleration", "consistency", "denoise", "batch_size", "reference"):
            getattr(self, name).setEnabled(not pollen)
        self._align_fields()

    def _load_depth_controls(self, path: str) -> None:
        load = NATIVE_CONFIGS.get(self.preset.currentData())
        if path and load:
            try:
                options = load(Path(path))
            except ValueError:
                return  # The full validation message is shown when starting a trial.
            if "threads" in options:
                self.threads.setText(str(options["threads"]))
            if "intermediate" in options:
                self.intermediate.setChecked(options["intermediate"])

    def _browse_rc_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择算法参数", "", "YAML (*.yaml *.yml)")
        if path:
            self.rc_config.setText(path)

    def is_pollen(self) -> bool:
        return self.preset.currentData() in (*POLLEN_PRESETS, *NATIVE_PRESETS, *NATIVE_CONFIGS)

    def preset_family(self) -> dict:
        name = self.preset.currentData()
        if name in DEPTH_PRESETS:
            return DEPTH_PRESETS
        if name in STRUCTURE_PRESETS:
            return STRUCTURE_PRESETS
        if name in SOURCE_PRESETS:
            return SOURCE_PRESETS
        if name in NATIVE_PRESETS:
            return NATIVE_PRESETS
        return POLLEN_PRESETS if name in POLLEN_PRESETS else PRESETS

    def _align_fields(self) -> None:
        enabled = not self.is_pollen() and self.alignment.currentData() != "none"
        for widget in (self.whitebalance, self.contrast, self.transform):
            widget.setEnabled(enabled)
        self.full_resolution_align.setEnabled(enabled and self.transform.isChecked())
        item = self.crop.model().item(1)
        item.setEnabled(enabled)
        if not enabled and self.crop.currentData() == "keep-size":
            self.crop.setCurrentIndex(0)

    def _sample_fields(self) -> None:
        mode = self.sample_mode.currentData()
        label, example = {"all": ("", ""), "stride": ("步长 / 偏移", "3 / 0,1,2"),
                          "range": ("起止 Z", "10,30"), "list": ("Z 编号", "1,5,9,12"),
                          "uniform": ("目标层数", "50,25,17,13,10")}[mode]
        self.sample_values.clear()
        self.sample_label.setText(label)
        self.sample_values.setPlaceholderText(example)
        self.sample_label.setVisible(mode != "all")
        self.sample_values.setVisible(mode != "all")
        self.endpoints.setEnabled(mode in {"stride", "range", "list"})

    def samples(self) -> list[SampleSpec]:
        mode = self.sample_mode.currentData()
        if mode == "all":
            return [SampleSpec()]
        text = self.sample_values.text().strip().replace("，", ",")
        endpoints = self.endpoints.isChecked() and self.endpoints.isEnabled()
        try:
            if mode == "stride":
                step, separator, offsets = text.partition("/")
                starts = [int(value) for value in offsets.split(",")] if separator else [0]
                return [SampleSpec(mode, step=int(step), offset=start, keep_endpoints=endpoints)
                        for start in dict.fromkeys(starts)]
            values = [int(value) for value in text.split(",")]
            if mode == "range":
                start, end = values
                return [SampleSpec(mode, start=start, end=end, keep_endpoints=endpoints)]
            if mode == "list":
                return [SampleSpec(mode, layers=tuple(values), keep_endpoints=endpoints)]
            return [SampleSpec(mode, count=value) for value in dict.fromkeys(values)]
        except ValueError as error:
            raise ValueError("请按抽层输入框内的示例填写整数。") from error

    def selected_options(self) -> EngineOptions | PollenEDFOptions | NativeOptions:
        if self.is_pollen():
            name = self.preset.currentData()
            try:
                default_threads = trials_for([name])[0].options.threads
                threads = int(self.threads.text().strip() or default_threads)
            except ValueError as error:
                raise ValueError("threads 参数格式无效。") from error
            if name == NATIVE_PRESET:
                return NativeOptions(threads=threads, intermediate=self.intermediate.isChecked())
            if name in DEPTH_PRESETS:
                path = self.rc_config.text().strip()
                values = depth_config(Path(path)) if path else {}
                return DepthMapOptions(**{**DEPTH_PRESETS[name], **values, "threads": threads,
                                          "intermediate": self.intermediate.isChecked()})
            if name in STRUCTURE_PRESETS:
                path = self.rc_config.text().strip()
                values = structure_config(Path(path)) if path else {}
                return StructureOptions(**{**STRUCTURE_PRESETS[name], **values, "threads": threads,
                                           "intermediate": self.intermediate.isChecked()})
            if name in SOURCE_PRESETS:
                path = self.rc_config.text().strip()
                values = source_config(Path(path)) if path else {}
                return SourceOptions(**{**SOURCE_PRESETS[name], **values, "threads": threads,
                                        "intermediate": self.intermediate.isChecked()})
            base = POLLEN_PRESETS[name]
            if name == RC_PRESET and self.rc_config.text().strip():
                path = Path(self.rc_config.text().strip())
                try:
                    values = load_rc_config(path)
                except (OSError, UnicodeError) as error:
                    raise ValueError(f"无法读取 RC 参数文件 ({error})。") from error
                base = {**base, "rc": values}
            return PollenEDFOptions(**{**base, "threads": threads, "depth": self.depth.isChecked(),
                                       "intermediate": self.intermediate.isChecked()})
        values = {name: getattr(self, name).currentData() for name in ("alignment", "crop", "acceleration", "consistency")}
        values.update({name: getattr(self, name).isChecked()
                       for name in ("transform", "full_resolution_align", "whitebalance", "contrast", "depth", "intermediate")})
        if values["alignment"] == "none":
            values.update(transform=True, whitebalance=True, contrast=True, full_resolution_align=False)
        elif not values["transform"]:
            values["full_resolution_align"] = False
        for name in ("denoise", "threads", "batch_size", "reference"):
            text = getattr(self, name).text().strip()
            try:
                values[name] = (float(text) if name == "denoise" else int(text)) if text else None
            except ValueError as error:
                raise ValueError(f"{name} 参数格式无效。") from error
        return EngineOptions(**values)

    def trials(self, names: list[str] | None = None):
        base_name = self.preset.currentData()
        base = asdict(trials_for([base_name])[0].options)
        current = asdict(self.selected_options())
        overrides = {name: value for name, value in current.items() if value != base[name]}
        if base_name in DEPTH_PRESETS:
            return [trial for preset in names or [base_name] for trial in trials_for(
                [preset], self.samples(), {k: v for k, v in overrides.items() if k != "method" or preset == base_name})]
        if "rc" in overrides:
            return [trial for preset in names or [base_name]
                    for trial in trials_for([preset], self.samples(),
                                            {key: val for key, val in overrides.items()
                                             if key != "rc" or preset == RC_PRESET})]
        return trials_for(names or [base_name], self.samples(), overrides)
