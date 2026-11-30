# PollenEDF V0.4 实拍细节保真

用新打光焦栈复查 28 个窗口和 62 个自动局部候选。最明显的改进出现在 15 × 13 px 的明暗反转区域。旧明场整图约为 182，冻结的 DetailPreserve 约为 116，Helicon B 约为 107。完整的源焦层序列显示，亮相位的强边缘早于暗结构候选 9 层。独立于反卷积的混合权重保留了原片可见的暗形态。 [原始亮度和权重数据](assets/reversal-curves.csv) · [E08 同位置对照](assets/reversal-with-e08.png)

![同坐标的旧融合、Helicon B、DetailPreserve 与 Wiener 对照](assets/20250423_000246_v004-reversal-1to1.png)

原生评分的收益依赖算子和结构。固定 DoG 尺度时，2 倍采样和原生评分的小颗粒平均偏差相同。原生 SML 无固定空间邻域时偏差略低。全原生独立权重在一些外壁和背景上产生退化，冻结方案因此以已验证的明场分布承接低频，把有证据的原生修正限制在细带及明暗反转位置。开发集 6 个小颗粒窗口的幅度误差减少量中位数为 0.0168。反转中心的亮度改善与周边结构退化均保留在记录中。 [焦点消融](assets/resolution-probes.csv) · [最终组合消融](assets/selected-ablation.json)

![29 层短栈外壁剖面](assets/rim-profile.png)

同一个 4096 × 3000、50 层视野在串行和有界并发调度下生成相同的全部 PNG。测得完整进程从 560.4 s 降至 182.2 s。 [原生分块一致性](assets/tile-consistency.json) · [完整视野哈希核对](assets/scheduler-parity.json)

5 个新打光整图和 16 个历史回归视野支持相对旧明场融合的小颗粒收益。新打光整图的同参数 Wiener 使 6 个可配对小颗粒窗的幅度误差均下降，外壁相关中位下降 0.0038。局部逐层 Wiener 在短栈上耗时 166.2 s，小颗粒幅度误差只减少约 0.0016。 [新打光整图](assets/full-comparison-paired.json) · [历史回归](assets/regression-comparison-paired.json) · [同参数 Wiener](assets/restoration-paired.json) · [局部逐层复原](assets/local-wiener.json)

冻结后复验三个不同日期的档案采集。DetailPreserve 的 3 个背景窗均优于 Helicon B，两个可配对小颗粒窗的幅度误差均更大。外壁只有一个有效配对，目前的整图与独立数据仍不足以支持全面替代 Helicon。 [独立输入](assets/independent-inputs.json) · [逐批次统计](assets/independent-comparison-paired.json)

![2026-10-29 档案采集的小颗粒原像素对照](assets/20261029_112634_v061-small-1to1.png)

[离线 HTML 报告](report.html) · [失败样本库及自动确认状态](assets/failure-evidence.json) · [冻结参数](assets/frozen.json) · [性能和 I/O](assets/performance.csv) · [算法和复跑](../../detail-preserve-v04.md)
