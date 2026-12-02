# PollenEDF V1.1 CPU 引擎

Windows x64 的 PollenEDF-Native 复现冻结 RC07 配方。EDF-Lab 中保留两个预设。用 `PollenEDF-RC` 复跑 Python 对照，用 `PollenEDF-Native` 跑独立 CPU 引擎。实际运行与回归证据见 [V1.1 实验报告](reports/production-native-v11/README.md)。

## Windows Release 构建

源码位于 [native](../native)。构建使用 C++17、OpenCV 4.14.0 的 core、imgproc、imgcodecs 及 Windows CNG。构建脚本关闭 OpenCL，启用 SSE2 基线和 OpenCV 的 AVX2 运行时分派。JPEG 和 PNG 库静态链接进 DLL。发布目录中的 EXE 可以直接调用同目录的 DLL。 [OpenCV 4.14.0 源码](https://github.com/opencv/opencv/tree/4.14.0)

本轮使用 LLVM-MinGW 20261117 UCRT x64、CMake 4.2.3、Ninja 1.13.0、NASM 2.16.03。NASM 用于开启 libjpeg-turbo 的 SIMD。也可用 Visual Studio 2022 的 C++ x64 工作负载和 CMake。使用预编译 OpenCV 时传 `-OpenCVDir`，并保持编译器、架构、静态 CRT 设置一致。 [LLVM-MinGW 发布包](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261117)

```powershell
# 从 EDF-Lab 根目录运行，填入本机解压目录。
& .\scripts\build_pollen_native.ps1 -OpenCVSource 'C:\deps\opencv-4.14.0' -Nasm 'C:\deps\nasm\nasm.exe'

# LLVM-MinGW 版。CMake 和 Ninja 可用绝对路径。
& .\scripts\build_pollen_native.ps1 -OpenCVSource 'C:\deps\opencv-4.14.0' -CMake 'C:\tools\cmake.exe' -Ninja 'C:\tools\ninja.exe' -LlvmMingwBin 'C:\deps\llvm-mingw\bin' -Nasm 'C:\deps\nasm\nasm.exe'

cmake --install build/pollen-native/engine --config Release --prefix dist/pollen-native
.\build\pollen-native\engine\bin\pollen-edf-native.exe --version
.\.venv\Scripts\python.exe -m pollen_edf doctor --backend pollen-native --json
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -q -m native
```

运行环境为 Windows 10 或更新版本的 x64 UCRT。将 EXE 和 DLL 放在应用私有目录，分发时随附 OpenCV、JPEG、PNG 等构建依赖和编译器运行时许可证。EDF-Lab 默认从 `build/pollen-native/engine/bin` 加载，也可用 `POLLEN_EDF_NATIVE_EXE` 指向任意已构建的 EXE。实验恢复会校验 DLL 和 EXE 的组合指纹。

## 运行

在 GUI 的预设框选 **PollenEDF-Native**。线程数可调，默认 12，默认分块 192 px。勾选 **保留中间结果** 才会输出焦层索引、置信度、细节改权重和原生结构支持图。日常输出为 `fused.png`、`stages.json` 和执行日志。GUI 与 EDF-Lab CLI 均走同一个 Python 后端的进程隔离、取消、超时和输出校验。

```powershell
$py = '.\.venv\Scripts\python.exe'
$index = '.\artifacts\production-rc-20261201\inputs\dev.json'
& $py -X utf8 -m pollen_edf fuse --input $index --view 20250423_000246_v004 --preset PollenEDF-Native
& $py -X utf8 -m pollen_edf benchmark --input $index --preset PollenEDF-Native --threads 12 --tile-size 192
& $py -X utf8 -m pollen_edf fuse --input $index --view 20250423_000246_v004 --preset PollenEDF-RC --rc-config docs/reports/2026-12-01-production-rc/assets/frozen-rc.yaml --no-depth
```

原生 EXE 的 `--request PATH` 接受无 BOM UTF-8 文本。依次写入 `POLLEN_EDF_V1`、线程数、分块边长、内存预算字节数、诊断开关、已存在的空输出目录，每项一行。随后按焦层顺序写每行一个 SHA-256、一个制表符、一个绝对源路径。空 SHA-256 字段表示使用调用方的完整性约定。用 EXE 的 `--version` 和 `--help` 检查加载的 DLL 版本与 CLI。

Python 进程接口是 `NativeEngine.fuse(FusionRequest(..., NativeOptions(...)))`。长驻进程可用 `NativeLibrary.fuse(paths, empty_output, options, hashes=...)` 直接调用同一个 C ABI。默认预算是 5 GiB 与当前可用物理内存 75% 的较小值，可以显式设置 `--memory-mib`。引擎按解码峰值及分块工作区分别限制并发，工作集放不下时返回具体错误。V1 接受 JPEG 和 PNG 的同尺寸 8 位或 16 位无符号焦层，支持 2–65,535 层并受预算限制。输入头部在分配解码图前核验尺寸。单边上限为 16,384 px，总像素上限为 32 Mi，单层编码文件上限为 96 MiB。16 位输入使用 RC07 的 8 位归一化。焦栈顺序由索引提供。

## 数据流和数值约定

1. 每层读取一次，在同一份压缩数据上验证 SHA-256 后解码。单个视野的 BGR 和灰度图保留在有预算约束的内存中。JPEG 解码与 Brightfield 粗评分并行执行。各线程只保存一张局部 guide 最大值图。
2. 权重体积保持 float16，受 192 MiB 上限控制。焦程平滑、中心层优先的并列处理、标签投票及轴向权重维持 RC07 约定。标签投票的比值先舍入到 float16。先完成粗评分归约，再执行分块融合。
3. 分块按金字塔相位对齐。32 px 底图边距覆盖三级金字塔，原生精评只扩展到细频带依赖的位置。每层候选外接矩形按 SML 的 8 px 有限支持补边。候选范围、结构纹理阈值、竞争峰、饱和抑制和端点保护沿用 RC07。可视化与性能记录区分候选访问像素和权重开关像素。
4. 每个 Tile 私有的源高斯金字塔提供基础频带及前两级修正。粗权重归一化后分块双线性插值，`w² × w²` 得到固定 p=4 的修正权重。两套累加器在重合区共用同一次拉普拉斯差值。基础分量单独重建、裁剪、舍入，再叠加两级频带修正并舍入输出。生产配方关闭亮暗反转与 Wiener。
5. 只保留每块核心像素。每个线程复用评分缓冲，结果块在输出图上互不重叠。线程池在一个视野内负责读图、评分、归约与分块阶段。OpenCV 算子单线程执行，整个流水线一次处理一个视野。PNG 写入临时文件，经 `FlushFileBuffers` 后发布。EDF-Lab 校验 PNG 完整性、尺寸和哈希，再移动至实验目录。

CPU 任务墙钟求和可超过阶段墙钟。报告保留两种口径。端到端基准从收到有序源路径与预期哈希起计时，包含读取、核验、解码、融合、编码、文件写入和输出验证。源路径索引和源哈希清单由采集或导入环节生成。报告中的首次启动指实验进程首次调用，系统文件缓存受 Windows 管理。

## C# 上位机接入设计

[C 头文件](../native/include/pollen_edf_native.h) 定义 ABI 1。当前导出 `pollen_edf_abi_version`、`pollen_edf_build_info`、`pollen_edf_fuse_v1`。原生 x64 请求结构为 72 字节，结果结构为 248 字节，焦层描述为 16 字节。C# 用 `LayoutKind.Sequential`、`uint`、`ulong`、`nint` 和固定长度 `double[15]` 匹配头文件。启动时核对版本和 `sizeof`。 [Microsoft P/Invoke 布局与生存期约定](https://learn.microsoft.com/en-us/dotnet/standard/native-interop/best-practices)

```csharp
[DllImport("pollen_edf_native.dll", ExactSpelling = true, CallingConvention = CallingConvention.Cdecl)]
internal static extern uint pollen_edf_abi_version();

[DllImport("pollen_edf_native.dll", ExactSpelling = true, CallingConvention = CallingConvention.Cdecl)]
internal static extern unsafe int pollen_edf_fuse_v1(
    RequestV1* request, ResultV1* result, byte* errorUtf8, nuint errorCapacity);
```

每个帧路径、预期哈希和输出目录均为调用者持有的 NUL 结尾 UTF-8。可以用 `Marshal.StringToCoTaskMemUTF8` 分配并成对释放。帧数组、委托和错误缓冲区保持到同步调用返回。进度回调在调用线程进行，返回非零可在阶段交界取消。上位机可在专用计算线程执行。返回码 0 表示成功，1 表示请求或资源设置错误，2 表示运行失败，3 表示取消，4 表示 DLL 正在处理某个视野。及时取消或硬超时可用原生 EXE 隔离，退出时回收作业对象。

调用者给每次执行独占的输出目录。失败的异常路径遵循原生返回码及日志，利用原始 SHA-256 核验后可重投给已锁定参数的 Helicon B 8/4。记录原生失败与回退结果的来源。若上位机改为直接交接内存帧，可用新版本 ABI 接收借用的 BGR8 指针、像素行步长、帧尺寸和释放回调，将在线 buffer 合约与文件入口分别版本化。

## 采集并行预研

M-A100 的约 17.5 秒采集周期允许在相机采集期间先完成单层解码、灰度和 Brightfield 评分。原生路径已有单层阶段边界。在线接口需要先声明预期层数、像素格式和分辨率，因为 coarse scale 取决于最后的层数。如层数变化，用已保留的原片按最终层数重算。完整焦栈和哈希封存后再归约焦层竞争、生成权重并融合。缓冲以字节计量，可用单个处理中的视野加一个采集中的视野作为初始拓扑。队列满时由采集调度施加背压。

在线实验分别记录从首层到交付、采集结束到交付、视野吞吐、相机掉帧和共享磁盘与 CPU 的竞争。离线 10 秒指标继续使用含完整 I/O 的端到端口径。目标工控机先按 121 个典型视野做离线验收，再实测资源重叠和回退。
