[CmdletBinding(DefaultParameterSetName = 'Source')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Source')][string]$OpenCVSource,
    [Parameter(Mandatory, ParameterSetName = 'Installed')][string]$OpenCVDir,
    [string]$BuildDir = 'build/pollen-native',
    [string]$CMake = 'cmake',
    [string]$Ninja,
    [string]$LlvmMingwBin,
    [string]$Nasm,
    [ValidateRange(1, 64)][int]$Jobs = 8
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$build = [IO.Path]::GetFullPath($BuildDir)

function Invoke-CMake {
    # Windows PowerShell 5.1 wraps redirected native warnings as error records.
    $ErrorActionPreference = 'Continue'
    & $CMake @args
    if ($LASTEXITCODE -ne 0) { throw "CMake returned $LASTEXITCODE." }
}

$generator = @('-G', 'Visual Studio 17 2022', '-A', 'x64')
if ($LlvmMingwBin) {
    if (!$Ninja) { throw 'Pass -Ninja for the LLVM-MinGW build.' }
    $bin = (Resolve-Path $LlvmMingwBin).Path
    $generator = @('-G', 'Ninja', "-DCMAKE_MAKE_PROGRAM=$((Resolve-Path $Ninja).Path)",
        "-DCMAKE_C_COMPILER=$bin/x86_64-w64-mingw32-clang.exe",
        "-DCMAKE_CXX_COMPILER=$bin/x86_64-w64-mingw32-clang++.exe",
        '-DCMAKE_BUILD_TYPE=Release')
}

if ($PSCmdlet.ParameterSetName -eq 'Source') {
    $opencv = (Resolve-Path $OpenCVSource).Path
    $opencvBuild = Join-Path $build 'opencv'
    $flags = @(
        '-DBUILD_LIST=core,imgproc,imgcodecs', '-DBUILD_SHARED_LIBS=OFF', '-DBUILD_WITH_STATIC_CRT=ON',
        '-DBUILD_TESTS=OFF', '-DBUILD_PERF_TESTS=OFF', '-DBUILD_EXAMPLES=OFF', '-DBUILD_opencv_apps=OFF',
        '-DBUILD_JAVA=OFF', '-DBUILD_opencv_python3=OFF', '-DBUILD_ZLIB=ON', '-DBUILD_JPEG=ON',
        '-DBUILD_PNG=ON', '-DBUILD_TIFF=ON', '-DBUILD_WEBP=ON', '-DWITH_IPP=OFF', '-DWITH_OPENCL=OFF',
        '-DWITH_OPENJPEG=OFF', '-DWITH_OPENEXR=OFF', '-DWITH_AVIF=OFF', '-DWITH_JPEGXL=OFF', '-DWITH_ITT=OFF',
        '-DWITH_TBB=OFF', '-DWITH_OPENMP=OFF', '-DWITH_LAPACK=OFF', '-DCPU_BASELINE=SSE2', '-DCPU_DISPATCH=AVX2'
    )
    if ($Nasm) { $flags += "-DCMAKE_ASM_NASM_COMPILER=$((Resolve-Path $Nasm).Path)" }
    Invoke-CMake -S $opencv -B $opencvBuild @generator @flags
    Invoke-CMake --build $opencvBuild --config Release --parallel $Jobs
    $OpenCVDir = $opencvBuild
} else {
    $OpenCVDir = (Resolve-Path $OpenCVDir).Path
}

$engineBuild = Join-Path $build 'engine'
Invoke-CMake -S (Join-Path $repo 'native') -B $engineBuild @generator "-DOpenCV_DIR=$OpenCVDir"
Invoke-CMake --build $engineBuild --config Release --parallel $Jobs
