[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Study,
    [Parameter(Mandatory)][string]$RebuiltExe,
    [Parameter(Mandatory)][string]$HeliconExe,
    [string]$History = 'artifacts/production-rc-20261201',
    [string]$Python = '.venv/Scripts/python.exe'
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $repo
try {
    $pythonBin = (Resolve-Path $Python).Path
    $rcStudy = (Resolve-Path $History).Path
    $rebuilt = (Resolve-Path $RebuiltExe).Path
    $helicon = (Resolve-Path $HeliconExe).Path
    $root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Study)
    if (Test-Path -LiteralPath $root) { throw "Choose a new study directory to preserve existing evidence: $root" }
    $prior = Join-Path (Split-Path $rcStudy) 'production-native-v11-20261202'
    $dev = Join-Path $rcStudy 'inputs/dev.json'
    $report = Join-Path $root 'report'
    $qa = Join-Path $root 'qa'

    function Invoke-Lab {
        & $pythonBin -X utf8 @args
        if ($LASTEXITCODE -ne 0) { throw "Study command returned $LASTEXITCODE." }
    }
    Invoke-Lab tools/depthmap_screen.py $rcStudy "$root/screen"
    foreach ($stage in 'pilot','dev','ablate') { Invoke-Lab tools/depthmap_runs.py $stage $rcStudy $root }
    Invoke-Lab tools/depthmap_quality.py freeze $rcStudy $root
    foreach ($stage in 'regress','locked-panel','repeat','tune','parity','operators','diagnose') {
        Invoke-Lab tools/depthmap_runs.py $stage $rcStudy $root
    }
    Invoke-Lab tools/depthmap_runs.py rebuilt $rcStudy $root --executable $rebuilt
    Invoke-Lab tools/depthmap_session.py $root $dev
    Invoke-Lab tools/depthmap_quality.py regress $rcStudy $root
    Invoke-Lab tools/depthmap_diagnostics.py $root $rcStudy "$report/assets"
    Invoke-Lab tools/native_benchmark.py --index $dev --all --engine native --output "$root/rc07-native"
    Invoke-Lab tools/native_regression.py --reference "$prior/reference" --reference "$prior/reference-expanded" --candidate "$root/rc07-native" --index $dev --features "$rcStudy/feature-dataset/views.json" --output "$root/rc07-native-qa" --require-full

    New-Item -ItemType Directory -Path $qa | Out-Null
    Invoke-Lab -m pollen_edf fuse --input $dev --view 20250423_000246_v008 --preset PollenEDF-DepthMap-Native --output "$qa/lab"
    @{helicon_fallback=$helicon} | ConvertTo-Json | Set-Content -LiteralPath "$qa/fallback.yaml" -Encoding utf8
    & $pythonBin -X utf8 -m pollen_edf fuse --config "$qa/fallback.yaml" --input $dev --view 20250423_000246_v008 --preset PollenEDF-DepthMap-Hybrid --timeout 0.001 --output "$qa/fallback"
    if ($LASTEXITCODE -ne 1) { throw 'The primary trial was expected to time out. Check its manifest.' }
    & $pythonBin -X utf8 -m pytest -q | Tee-Object -FilePath "$qa/pytest.txt"
    if ($LASTEXITCODE -ne 0) { throw 'pytest failed.' }
    & $pythonBin -X utf8 -m pytest -q -m native | Tee-Object -FilePath "$qa/pytest-pinned.txt"
    if ($LASTEXITCODE -ne 0) { throw 'Pinned focus-stack integration failed.' }
    Invoke-Lab tools/depthmap_report.py $root $rcStudy $report
    Write-Output (Join-Path $report 'report.html')
} finally {
    Pop-Location
}
