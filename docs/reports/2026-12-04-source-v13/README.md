# PollenEDF V1.3 · 实拍验证与源焦层融合

[打开 HTML 实验报告](report.html) · [冻结输入和试验资产](assets/) · [完整运行目录](../../../artifacts/source-v13-20261204/)

**RC07-native 继续作为生产接入候选。** V13-09 通过开发机的默认配置性能与稳定性门槛，留出画质触发严重退化、HF 幅度和修复率门槛。V1.3 以独立实验引擎接入工作台。 [验收明细](assets/acceptance.json)

本轮使用 `D:\PollenTiming-20261204` 的连续扫焦实拍作为主数据。E 盘 `E:\新打光方案\各焦层图片` 的 40 个历史视野用于回归。两处原片均按 SHA-256 核验，实验产物统一写入 EDF-Lab。新采集同一坐标的阶梯复拍和试拍归入同一空间组。原始记录缺少颗粒身份、独立物理批次和微米标定。历史 v008 按原顺序保留 29 层。

连续扫焦主网格有 121 个完整 4096×3000、50 层视野。按行冻结为开发 44、验证 22、留出 33、缓冲 22。逐视野复核确认 29 个连续扫焦视野的整体清晰度代理峰落在首尾两层。阶梯复拍的 121 栈也全部通过完整性检查，39 栈触及端点，其中 27 个名义 XY 在两种采集都触及端点。历史数据的局部端点风险中位数为 0%，新连扫为 13.0%。该边界风险需要通过更长焦程的复拍定位。

44 个开发视野及 22 个验证视野均完成 RC07-native、V1.2 phase 和 Helicon B 8/4。另有 6 个视野完成 Helicon A、B 5/4、C、focus-stack、DM04 和 DH02。冻结后在 8 个留出视野补跑了 Helicon A、B 5/4 和 C。开发集小颗粒 HF 幅度误差中位数在 RC07 和 V1.2 均为 0.095，验证集两者均为 0.075。Helicon B 8/4 的相位代理误差较低，RC07 在配对窗口的 HF 相关性较高。商业结果自动裁切，结构比较使用通过匹配核验的原像素裁片。商业版本、尺寸、日志与局部偏移见报告资产。

结构类别、源层和修复率为自动代理。所有翻转、退化、覆盖率结论均对应实际视野、坐标和分母。百分比不可解释为花粉分类准确率。性能为 Intel Core i7-14700K 开发机实测。目标工控机验收待执行。

## 失效归因与候选冻结

在 52 个开发源片探针中，20 个小颗粒代理的 RC07 高频幅度误差中位数为 0.103。高频锁源降至 0.073，联合锁定高频和中频降至 0.057。五个反转探针的低频暗源差量将中位亮度误差从 20.3 DN 降至 8.0 DN，同时使 HF 幅度误差从 0.164 增至 0.322。受限局部配准在该面板未通过双侧独立确认。上述结果为源片干预上限，实用算法仍需找到同一结构并分配有效权重。 [干预结果](assets/oracle-baseline-dev.json)

在另外三个开发视野的 37 个探针中，K 从 3 扩到 7 后，HF 原始精确源层命中率从 81.1% 升至 91.9%。K=9 仍为 91.9%。K=7 筛选后实际保留率为 62.2%，原片目标层平均有效权重为 7.2%。固定指数 1、2、4、6、8 在三视野扫描面板上的小颗粒中位数收益均为零。后续优先改进剪枝后的源位置确认与源层权重分配，并用更长焦程复拍明确哪些结构有可恢复的源片证据。 [候选逐层统计](assets/candidate-recall-candidates-dev.csv) · [固定指数扫描](assets/sweeps-dev.json)

冻结实验方案为 V13-09，采用 K=7、分频选层、置信度自适应和结构保护。22 个验证视野上新增严重和轮廓事件均为零。小颗粒修复为 1/20，触发修复的三个代理中一项达到修复判据。第二轮原像素频带校验仅在开发面板带来约 1.2% 的中位收益，验证时收益消失。第二轮暗相位分支在开发面板未获得通过两侧相邻层门控的修复锚点。 [验证选型与失败项](assets/selection-validation.json) · [冻结身份](assets/candidate-freeze.json)

留出回放期间，N110–N121 的原目录变为不可用。定位到移动后的原片后，从只读路径复制 600 帧到 `datasets/source-v13-recovered-20261204`。每帧副本均与冻结 SHA-256 一致。回放延用原划分、帧序、字节及冻结二进制，保留中断记录。运行脚本补充了路径映射和外部异常记录。 [原片哈希与副本路径](assets/input-relocation.json) · [初次中断日志](assets/heldout-interrupted.log) · [冻结后记录](assets/freeze-addendum.json)

## 冻结后的空间留出结果

33 个视野均保持 4096×3000。小颗粒代理共 97 个，V13-09、V1.2 和 RC07-native 的 HF 幅度误差中位数均为 0.1083。候选尝试改变 6 个代理探针，18 个基线失真代理中 0 个修复达到判据。N093/wall-like-01 的 HF 相关下降 0.0448，触发 1 个严重退化事件，未新增双暗谷或双轮廓代理。外壁梯度覆盖、孔沟 MF 和反转误差的配对中位数通过保护门槛。 [留出逐项证据](assets/heldout-heldout.json)

8 个留出视野中的 47 个诊断探针都能在原始候选表找到 HF 和 MF 目标层。HF 筛选后还保留 29/47，平均实际源权重为 3.76%。MF 筛选后保留 43/47，平均实际源权重为 0.24%。这与开发面板共同指向候选筛选和有效源贡献。目标源层基于真实原片的自动代理。 [留出候选诊断](assets/candidate-recall-heldout-frozen.csv)

在同位置结构比较中，Helicon B 8/4 的 HF 幅度误差与暗相位误差较低，自研输出的小颗粒 HF 相关略高，并保持相机尺寸。商业输出自动裁切。报告记录估计的配准变换、接受的局部偏移与可配对分母，精确裁切原点缺少应用记录。开发机上 V13-09 的 33 个标准栈端到端 P50 / P95 / P99 为 3.182 / 3.373 / 3.408 秒，单视野峰值为 2.68 GiB。RC07-native 和 Helicon B 8/4 的同组端到端 P95 为 3.070 和 6.126 秒。 [原生 Profiling](assets/profiling.csv) · [参考配准证据](assets/reference-geometry.json)

同一进程连续完成 121/121 栈，63 个已有单视野成片的任务逐字节一致。P50 / P90 / P95 / P99 / 最大值为 3.655 / 5.288 / 6.888 / 7.386 / 7.393 秒，峰值工作集 2.77 GiB。最慢七次的 RC07 分块阶段中位数由全组的 2.00 秒升至 4.00 秒，PNG 编码由 0.44 秒升至 0.83 秒。句柄数量稳定在 102。 [连续运行记录](assets/soak-trials.csv) · [连续运行逐阶段数据](assets/soak-profiling.csv)

历史 40/40 个视野完成全图回归，新增严重项、双轮廓与双暗谷代理均为零。两个实拍视野在线程 1、8、12、16 与 Tile 128、192、256、320 的已测组合上产出一致。单线程用于确定性对照，实测最慢的 N033 为 36.55 秒。取消、超时、损坏 JPEG、错误哈希以及 Helicon B 8/4 回退均按预期执行。pytest 77 项通过，固定 focus-stack 发布版集成测试单独通过。独立构建的原生基线通过 18 项兼容性测试。 [历史全图回归](assets/historical-full-field.csv) · [工程边界](assets/engineering.json) · [测试](assets/pytest.txt) · [原生基线复建测试](assets/legacy-rebuild-pytest.txt)

## 数据和复跑

安装依赖和固定 1.5 发布版可使用仓库的 `scripts/setup.ps1`、`scripts/setup_focus_stack.ps1`。以下命令在仓库根目录执行。冻结历史 RC07、V1.2 与 DepthMap 证据目录的二进制由脚本按记录校验。

```powershell
$py = '.venv/Scripts/python.exe'
$study = 'artifacts/source-v13-rerun'
$capture = 'D:\PollenTiming-20261204'
$helicon = 'D:\Helicon Focus 8\_HeliconFocus.exe'
$cmake = (Resolve-Path 'artifacts/v11-build-tools/Lib/site-packages/cmake/data/bin/cmake.exe').Path
$ninja = (Resolve-Path 'artifacts/v11-build-tools/Scripts/ninja.exe').Path
$clang = (Resolve-Path 'artifacts/v11-toolchain/llvm-mingw-20261117-ucrt-x86_64/bin/x86_64-w64-mingw32-clang++.exe').Path
$opencv = (Resolve-Path 'build/pollen-native/opencv').Path

& $cmake -S native -B build/source-v13 -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" "-DCMAKE_CXX_COMPILER=$clang" "-DOpenCV_DIR=$opencv" -DCMAKE_BUILD_TYPE=Release
& $cmake --build build/source-v13 --target pollen-edf-source --parallel 4
# 原采集目录完整时重新做采集审计
# & $py -X utf8 tools/source_v13_audit.py "$study/audit" --capture $capture
# 按当前已核验副本回放本次冻结输入
$recorded = 'artifacts/source-v13-20261204'
New-Item -ItemType Directory -Path $study -Force | Out-Null
Copy-Item -LiteralPath "$recorded/audit" -Destination "$study/audit" -Recurse
Copy-Item -LiteralPath "$recorded/input-relocation.json" -Destination "$study/input-relocation.json"
& $py -X utf8 tools/source_v13_study.py $study baseline --views N003 N014 N033 N063 --methods RC07-native V1.2 Helicon-B8-4 --helicon $helicon
& $py -X utf8 tools/source_v13_compare.py $study dev baseline --label pre-tuning --freeze-gates
& $py -X utf8 tools/source_v13_study.py $study baseline --methods RC07-native V1.2 Helicon-B8-4 --helicon $helicon
& $py -X utf8 tools/source_v13_study.py $study baseline --views N003 N014 N033 N044 N063 N074 --methods Helicon-A Helicon-B5-4 Helicon-C focus-stack DM04 DH02 --helicon $helicon
& $py -X utf8 tools/source_v13_compare.py $study dev baseline --label baseline
& $py -X utf8 tools/source_v13_compare.py $study validation baseline --label baseline
& $py -X utf8 tools/source_v13_stepped.py $study "$capture/stepped-11x11x50-verified-20261204-132225"
& $py -X utf8 tools/source_v13_restoration.py $study
& $py -X utf8 tools/source_v13_oracle.py $study --split dev --views N014 N027 N033 N044 --depthmap --label baseline-dev
& $py -X utf8 tools/source_v13_study.py $study round1 --splits dev --panel --methods V13-02 V13-03 V13-04 V13-05 V13-06 V13-07 V13-08 V13-09
& $py -X utf8 tools/source_v13_compare.py $study dev baseline round1 --label round1
& $py -X utf8 tools/source_v13_study.py $study round2 --splits dev --panel --methods V13-09 V13-R2-bands V13-R2-phase V13-R2-both
& $py -X utf8 tools/source_v13_compare.py $study dev baseline round2 --label round2
& $py -X utf8 tools/source_v13_study.py $study selection --splits validation --methods V13-09 V13-R2-bands V13-R2-phase V13-R2-both
& $py -X utf8 tools/source_v13_compare.py $study validation baseline selection --label selection
& $py -X utf8 tools/source_v13_study.py $study sweeps --splits dev --views N014 N033 N044 --methods V13-K3 V13-K5 V13-09 V13-K9 V13-P1 V13-P2 V13-P4 V13-P6 V13-P8
& $py -X utf8 tools/source_v13_compare.py $study dev baseline sweeps --label sweeps
& $py -X utf8 tools/source_v13_study.py $study candidate-maps --splits dev --views N014 N033 N044 --methods V13-K3-maps V13-K5-maps V13-09-maps V13-K9-maps V13-R2-bands-maps
& $py -X utf8 tools/source_v13_oracle.py $study --split dev --views N014 N033 N044 --map-stage candidate-maps --label candidates-dev
& $py -X utf8 tools/source_v13_accept.py $study freeze --label selection --methods V13-09 V13-R2-bands V13-R2-phase V13-R2-both
$lock = Get-Content "$study/candidate-freeze.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$candidate = $lock.name
& $py -X utf8 tools/source_v13_study.py $study heldout --splits heldout --methods RC07-native V1.2 Helicon-B8-4 $candidate --helicon $helicon
& $py -X utf8 tools/source_v13_compare.py $study heldout heldout --label heldout
& $py -X utf8 tools/source_v13_study.py $study heldout-maps --splits heldout --views N089 N094 N099 N103 N108 N113 N117 N121 --methods "$candidate-maps"
& $py -X utf8 tools/source_v13_oracle.py $study --split heldout --views N089 N094 N099 N103 N108 N113 N117 N121 --map-stage heldout-maps --label heldout-frozen
& $py -X utf8 tools/source_v13_accept.py $study soak
& $py -X utf8 tools/source_v13_accept.py $study history
& $py -X utf8 tools/source_v13_accept.py $study engineering --helicon $helicon
& $py -X utf8 tools/source_v13_accept.py $study qa
& $py -X utf8 tools/source_v13_study.py $study heldout --splits heldout --views N089 N094 N099 N103 N108 N113 N117 N121 --methods Helicon-A Helicon-B5-4 Helicon-C --helicon $helicon
& $py -X utf8 tools/source_v13_compare.py $study heldout heldout --label heldout
& $py -X utf8 tools/source_v13_accept.py $study acceptance
& $py -X utf8 tools/source_v13_report.py $study "$study/report"
```

复跑会用当前构建重新验证原始轮次的开关。报告的逐试次 CSV 保留了当时使用的两个可执行文件身份。原始第一轮二进制位于 `artifacts/source-v13-20261204/round1-evidence/`，冻结版位于 `release/`。

## 实验引擎

工作台选择 `PollenEDF-Source-V1.3`，加载 `configs/source-v13/frozen.yaml`。CLI 使用相同 YAML 和后端。

```powershell
& .venv/Scripts/python.exe -X utf8 -m pollen_edf benchmark --backend pollen-source --input artifacts/source-v13-20261204/audit/dev.json --view N014 --source-config configs/source-v13/frozen.yaml --intermediate --output artifacts/source-v13-ui-cli
```

诊断的原尺寸焦层图、置信图和修复掩膜保留相机网格。`v13-*-raw`、`v13-*-layers`、`v13-*-weights` 每个候选排名纵向拼接一个 16 px 间距的网格，层编号从 1 起，0 表示空候选。权重取锚点处的实际保护后权重，用 0–65535 编码。`--no-intermediate` 与工作台关闭中间结果选项均可关闭诊断。

Linux 和 macOS 可阅读报告。V1.3 原生引擎的构建、实拍回放及进程连续运行面向 Windows x64。
