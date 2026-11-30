# EDF-Lab V0.4 原生像素细节保真

V0.4 先复放同一焦栈上的 Brightfield-Context 评分、焦层索引和金字塔权重，再增加独立的 `PollenEDF-DetailPreserve`。研究运行使用用户指定的新打光原始焦层和冻结的历史对照。原始文件由 SHA-256 核对，按 SN 顺序读取。图像值以相机 JPEG 编码亮度为单位，Z 文件名数字保留在记录中。

## Oracle 和损失归因

开发的六个视野与两个历史回归重点视野提供 28 个 256 × 256 窗口。短栈外壁和明暗反转各保留独立相机坐标的局部特征。每个窗口可包含多个焦层候选。原始候选由以前冻结的源结构锚点和已记录的原片证据确定，人工确认可通过 `oracle-review-template.json` 的视野、窗口和探针键填写 SN。用 `--confirmations` 和新的输出目录复验提交了人工选择的结果。

O00 至 O07 顺序对应源候选、原算法选中层、逐像素硬融合、原权重直接软融合、先前保存的金字塔整图、固定参数 E04、Helicon B 和局部权重约束。O00、O01 的局部图根据每个探针自己的选择生成，窗口概览使用一个代表层。O07 以局部淡入淡出的方式将所记录候选加入原融合，JSON 明确记录其自动或人工来源。实际各频带权重在对应金字塔位置取样，并给出权重熵、前 1/3/5 层质量、距候选超过四层的质量和有效层数 `1 / Σw²`。

原生算子包括 SML、Tenengrad、DoG、两尺度 Laplacian、明场带通和噪声感知高频能量。固定尺度比较按原图像素定义滤波和平滑范围，再按采样调整核参数。下采样本身仍改变可见频率，报告同时保留各网格独立挑选的算子或尺度。自动候选的 SN 偏差用来比较这些选择，人工确认字段为空时没有真实焦层误差。 [焦点评价算子原始研究](https://www.sciencedirect.com/science/article/pii/S0031320312004736)

R00 用原明场全图评分复放。R01、R02、R03 在 3×、2×、原生网格使用固定像素尺度 DoG。R04 用 3× 粗峰前后各三层的原生响应。W00–W07 比较硬选层、直接软融合、旧式轴向先验、窄窗、峰宽、Top-3、多峰和低置信保守权重。B01–B05 逐步加入频带指数、置信权重和独立细带。G00–G05 检查近白截断、反号结构证据和联合权重。H00–H08 在旧明场低频先验上比较细带集中和光斑校正的组合。 [评分参数和结果](reports/2026-11-30-detail-preserve/assets/resolution-settings-and-results.json) · [全原生权重消融](reports/2026-11-30-detail-preserve/assets/native-weight-summary.json)

## DetailPreserve 引擎

整图在原生网格上计算局部焦点评分、竞争峰、连续峰宽、置信度和近白支持。旧明场分布提供低频先验。源结构足够、原生焦点和历史焦点临近且没有强反转证据时，最细两个拉普拉斯频带向平方后重新归一化的权重连续过渡。独立的细频带响应可参与邻焦层权重。轴向窄窗、峰宽、Top-3、多峰和低置信保守权重均保留为可配置消融。

离焦光斑检测要求紧凑亮结构同时有近白证据，并在相同位置出现可持续的反号紧凑结构。通过校验的暗相位仍由多层共同贡献，按相邻层稳定性、带通响应和局部对比加权。修正作用于各频带参与权重，保留已有颜色通道和真实源层。没有反转证据的强亮背景按原有分布处理。

Tile 的边距由显式有限半径评分核、光斑支持范围、空间约束和金字塔分析与上采样共同确定。带边距的外区从整图原点对齐整倍金字塔采样格。每个内区只写一次。工作进程逐张解码到一个磁盘映射数组，每个并发任务至多保留一个带边距 Tile，单次最多四个 Tile 同时处理。视野仍逐个执行。阶段记录包含暂存字节、读入 Tile 字节、读写耗时、全图计算时间和进程树 RSS 采样。实际对照对同一块大裁片比较未分块与 256、512、1024 像素分块。 [拉普拉斯金字塔原始论文](https://cs.nyu.edu/~fergus/teaching/comp_photo/readings/BurtAdelson1983-LaplacianPyramid.pdf)

`depth-index.png` 和 `focus-index.png` 将原生分析的索引表示为 1 基选层序号。`focus-peak-width.png` 从主峰两侧各检查最多五层，统计连续超过峰值 78% 的层数。`competing-peak.png` 表示主峰 ±3 层外的最强响应位置，无远端响应时与主峰相同。`high-frequency-layer.png`、`mid-frequency-layer.png` 和 `low-frequency-layer.png` 表示实际相应频带最大权重的层号。`focus-entropy.png` 将低频权重熵除以 `log(层数)` 后映射至 8 位。`effective-layer-count.png` 以 16 位整数存储有效层数乘 256，最大表示约 256 层。光晕风险由频带峰位分歧和远端竞争响应共同生成，近白风险结合截断与反转证据。`valid-region.png` 标出原始相机坐标有效区域。

## 评价和使用限制

同坐标强度、固定位置和局部位移校对后的结构相关均从同一原片锚点计算。局部暗色阈值面积和 IoU 描述外观一致性，人工分割、粒径和真实表面深度需要单独的标注。外壁剖面记录主要暗谷、相邻暗谷和 10–90% 上升沿。饱和比例与背景高通值使用预先固定的源窗口。有证据的 F1–F8 标记和自动候选附在报告的失败样本库。

00:41:57 的 16 个视野作为历史回归组。独立档案从其他采集日期和批次选择，并核对与历史输入索引的文件哈希。该组的成像条件与新打光组有差别，应查看各批次统计。现有资料没有本批可核验的 YOLO 模型和识别标注。

## 实拍开发证据

- 在 28 个窗口定位到 62 个自动局部候选。开发组有三个探针与 Helicon B 的局部对齐结构相关至少 0.80，Helicon 对该结构的相对带通幅度低于 0.90。原片在这些位置保留了更明显的同向纹理。源层的离焦和相机噪声仍限制该对照的解释。
- 10 个有充分原片纹理的开发小颗粒探针中，直接软融合相比硬融合的相对细节幅度中位下降 0.117，改用金字塔后再降 0.005，固定 Wiener 后回升 0.033。普通小颗粒主要在混合时衰减，明暗反转探针的错误在选层时已经出现。 [逐探针阶段对照](reports/2026-11-30-detail-preserve/assets/oracle-fusion-stages.csv)
- 明暗反转探针在 Z=+2 的亮度约为 249，Z=+12 有较强亮边响应且探针已无近白像素，Z=+30 可见约 103 的暗结构。旧算法的细频带最高权重在 Z=+12，早于暗结构候选 9 层。原软融合约 201、金字塔约 182、后置 Wiener 约 182、Helicon B 约 107。旧算法在这个探针首先选错结构，软融合继续保留了错误亮相位。以暗结构候选的 ±4 层为界，最细频带的远端贡献从 90.9% 降至 10.7%。空间平均权重的有效层数从 2.93 增至 9.25，修正由多层暗相位观测共同支撑。 [逐频带统计](reports/2026-11-30-detail-preserve/assets/reversal-band-audit.json)
- 固定 DoG 像素尺度时，2× 与原生网格在小颗粒锚点的平均偏差都是 0.20 SN。选用原生 SML 时为 0.10 SN，旧自动评分为 0.30 SN。少量样本的收益小于一个焦层，原生评分和各类邻域候选在反转探针仍出现亮斑峰。SML 的 62% 固定邻域使小颗粒代表峰偏差从 0.10 升到 0.30 SN，在短栈小颗粒探针上将代表峰由 SN 25 移到 SN 27。各探针内像素落在候选 ±2 层的平均比例则由 49.4% 升至 83.5%，说明固定邻域能增强空间一致性，同时改变局部响应峰。 [同尺度邻域对照](reports/2026-11-30-detail-preserve/assets/context-settings-and-results.json)
- 全原生独立权重方案加重了部分外壁和背景退化。最终 H07 只在有源对照的频带和位置重新分配权重。6 个开发小颗粒窗口的幅度误差减少量中位数约 0.0168，5 个改善。反转窗口的亮度降到约 116，同时其较大外壁窗口的结构相关为开发组最明显的局部退化，需结合 1:1 图判断修正范围。
- 1112 × 784 实拍裁片在 256、512 和 1024 Tile 上与未分块结果的输出像素和原生索引完全一致。冻结的整图 Tile 为 512，边距 88 px。
- 在同一 4096 × 3000、50 层反转视野，单 Tile 串行和最多四个 Tile 并发的成片及全部诊断 PNG 的 SHA-256 相同。进程耗时由 560.4 s 降至 182.2 s，采样峰值进程树 RSS 由 2937 MiB 变为 4905 MiB。
- 5 个原尺寸视野上，小颗粒幅度误差相对明场整图的配对中位收益为 0.0215，6 个窗口中 5 个改善。较大的反转窗口相关性下降 0.261，背景残差的中位增量为 0.0044。对照 Helicon B，DetailPreserve 在 8 个外壁窗口中有 7 个局部结构相关更高，5 个可配对小颗粒窗口的幅度误差均更大。短栈右缘剖面在 x=378 px 只有一个达到阈值的暗谷，10–90% 上升沿为 10.17 px，Helicon B 为 9.72 px。新打光整图端到端实测为 117–182 s。 [整图配对](reports/2026-11-30-detail-preserve/assets/full-comparison-paired.json) · [实测法向剖面](reports/2026-11-30-detail-preserve/assets/rim-profile.json)
- 三个高亮背景窗口分别有 16.2%、30.0% 和 42.2% 的像素在所有输入层的三个通道都达到 250，所测 JPEG 的亮度余量不足。历史回归视野 `20250423_004157_v008` 的外壁探针在首层 SN 1、Z=-40 达峰，提示该位置存在焦程覆盖风险。 [焦程端点和失败证据](reports/2026-11-30-detail-preserve/assets/failure-evidence.json)

## 几何和同参数复原

5 个整图的同位置小颗粒对照中，D04 相对 E04 的幅度误差中位增加 0.0373，4 个可配对的整图 E08 窗口中增加 0.0356。在 15 × 13 px 反转中心，既有 512 px 裁片的 E08 约为 153.8，D04 整图在该坐标约为 116.1。 [E08 同位置原像素图](reports/2026-11-30-detail-preserve/assets/reversal-with-e08.png) · [图像来源和亮度](reports/2026-11-30-detail-preserve/assets/reversal-with-e08.json)

- 限制平移和倍率的 4 个窗口中，任何一种几何校正的逐层相关性中位变化均为 0。通过相位门槛的最大亚像素平移为 0.47 px，经局部支持的最大平移为 0.40 px，尺度候选范围为 0.994–1.006。现有证据无法将外壁随 Z 变化明确归因为机械运动或倍率变化。最终整图保留相机坐标。 [逐层几何对照](reports/2026-11-30-detail-preserve/assets/geometry.json)
- 整图 D05 使用同一 E04 Wiener 参数后，6 个小颗粒窗口全部改善，幅度误差减少量中位数为 0.0332。外壁相关中位下降 0.0038，背景残差持平，反转中心仍约 116。与同参数 Wiener 的 Helicon B 对照，D05 的外壁结构相关中位高 0.0798，小颗粒幅度误差中位高 0.0493。D05 的复原与 PNG 写出实测用时 6.0–6.3 s。 [整图 Wiener 配对](reports/2026-11-30-detail-preserve/assets/restoration-paired.json)
- D06 在 29 层短栈上实测 166.2 s，原融合为 117.2 s。约 266 万次像素访问获得了复原混合权重，带卷积上下文的矩形重叠使实际求解量达 5.76 亿次像素访问，高于各层全幅覆盖一次的 3.56 亿。小颗粒幅度误差只减少约 0.0016，短栈外壁窗的相关性小幅降低。 [D06 复原粒度、耗时及图像比较](reports/2026-11-30-detail-preserve/assets/local-wiener.json)
- 商用 A/B/C 各在 2 个真实视野上运行。6 个共同匹配窗口中，B 半径 5、平滑 4 的综合得分最高。与 D04 重合的 4 个外壁窗口中，该组合有 3 个相关性较低，2 个重合小颗粒窗口的幅度误差均更小。 [Helicon 实际运行顺序、参数和配对结果](reports/2026-11-30-detail-preserve/assets/helicon-tuned.json)

## 历史回归

16 个历史视野按原相机坐标复验带上下文的裁片。与 Brightfield-Context 配对时，17 个小颗粒窗口的幅度误差均减少，中位收益为 0.0295。外壁相关中位提高 0.0018，背景残差中位增加 0.0050。与 Helicon B 配对时，17 个外壁窗口和 16 个背景窗口均有收益，15 个小颗粒窗口中有 14 个的幅度误差更大。D05 相对同参数的 Helicon B + Wiener 在 13 个可配对小颗粒窗中改善 11 个，这个结果依赖对照也应用相同的复原参数。 [全部配对及视野分组](reports/2026-11-30-detail-preserve/assets/regression-comparison-paired.json)

## 独立采集复验

H07 冻结后从原图备份索引了三个独立采集，分别为 `20261029_112634_v061`、`20261104_150247_v061` 和 `20261111_105100_v106`。每个视野均为 4096 × 3000、30 层。90 张原片的 SHA-256 与已知实验索引无重复。各视野完整重跑 Brightfield-Context、Helicon B、D04 及同参数复原对照。D04 实测约 120 s，峰值进程树 RSS 为 3324–3370 MiB。 [输入索引摘要](reports/2026-11-30-detail-preserve/assets/independent-inputs.json) · [整图资源](reports/2026-11-30-detail-preserve/assets/performance.csv)

与 Helicon B 配对时，3 个背景窗口的残差均下降，中位下降 0.0672。两个可配对小颗粒窗的幅度误差均增加，中位增加 0.0148。唯一符合配对条件的外壁窗相关提高 0.4292，单窗增益不足以评估跨批次外壁表现。D05 在两个小颗粒窗口中改善一个、另一个与 D04 持平，三个背景窗的残差均比 D04 增加。本批次的结果支持背景收益，整图和独立复验尚未显示对 Helicon 的全面优势。 [逐视野结果](reports/2026-11-30-detail-preserve/assets/independent-compared.csv) · [按批次配对](reports/2026-11-30-detail-preserve/assets/independent-comparison-paired.json)

## 下一轮复验重点

软件端优先复核反转修正的空间支持范围。当前修正降低 15 × 13 px 内的错误亮度，周边结构相关同时有退化。人工确认暗颗粒、孔沟和重叠轮廓的局部焦层，再验证弱纹理的软融合和中低频兼容性。局部逐层 Wiener 的实测质量收益和重复计算量支持继续以 D04、D05 与历史 E04、E08 做对照。

采集端宜在固定同一视野的条件下另拍较低曝光和扩展焦程的焦栈，直接检验全层近白区与端点峰能否改善。相机坐标的像素级结果已有记录，粒径、孔沟形态和识别有效性需要可核验的人工标注与固定版模型。Wiener 参数仍为经验参数，实际光学 PSF 需单独标定。

## 实验运行

日常运行从 GUI 预设菜单或 CLI 选择 `PollenEDF-DetailPreserve`。以下命令保持完整原生尺寸和景深诊断。`--detail-config` 可读取与官方冻结预设同结构的 YAML。

~~~powershell
.\scripts\run.ps1 fuse --input '.\artifacts\detail-preserve-20261130\inputs\dev.json' --view 20250423_000246_v008 --preset PollenEDF-DetailPreserve --intermediate
~~~

可从冻结研究记录复算某点或小窗口的真实频带权重。下面复查历史反转窗口，输出中包含每层 SN、Z、对应频带权重和有效参与层数。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 .\tools\detail_query.py '.\artifacts\detail-preserve-20261130' --split dev --view 20250423_000246_v004 --roi 1501 1985 15 13
~~~

以下命令使用新的实验目录。先完成新打光实验与 V0.3 反卷积对照，提供 `--history` 和 `--restoration` 所指的已运行目录。试验按顺序执行并保留每次尝试。独立数据路径、Helicon 可执行文件和验证视野在研究 YAML 中设置。

~~~powershell
$lab = '.\.venv\Scripts\python.exe'
$out = '.\artifacts\detail-preserve-rerun'
& $lab -X utf8 .\tools\detail_oracle.py --output $out
& $lab -X utf8 .\tools\detail_benchmark.py $out
& $lab -X utf8 .\tools\detail_fusion_trial.py $out
& $lab -X utf8 .\tools\detail_hybrid_trial.py $out
& $lab -X utf8 .\tools\detail_hybrid_trial.py $out --refine
& $lab -X utf8 .\tools\detail_full.py tile $out
& $lab -X utf8 .\tools\detail_full.py scheduler $out
& $lab -X utf8 .\tools\detail_full.py full $out
& $lab -X utf8 .\tools\detail_validate.py full $out
& $lab -X utf8 .\tools\detail_validate.py restoration $out
& $lab -X utf8 .\tools\detail_geometry.py $out
& $lab -X utf8 .\tools\detail_post.py commercial $out
& $lab -X utf8 .\tools\detail_post.py local $out
& $lab -X utf8 .\tools\detail_validate.py regression $out
& $lab -X utf8 .\tools\detail_full.py independent $out
& $lab -X utf8 .\tools\detail_validate.py independent $out
& $lab -X utf8 .\tools\detail_report.py $out
~~~

复原组合沿用 E04 的经验 Gaussian σ 1.2 px、正则化 0.035、噪声门控及修正上限。局部逐层复原先确定最细频带中实际贡献，再按掩膜和邻域边距求解，记录重叠区域实际处理的像素访问量。商业 A/B/C 比较记录运行版本、配置和原始 SN 顺序。 [Helicon Focus 8 官方命令行文档](https://www.heliconsoft.com/focus/help/english/HeliconFocus.html) · [V0.4 参数与实际结果](reports/2026-11-30-detail-preserve/report.html)
