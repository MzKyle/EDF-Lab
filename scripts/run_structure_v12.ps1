[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Study,
    [string]$History = 'artifacts/production-rc-20261201',
    [string]$Python = '.venv/Scripts/python.exe',
    [string]$HeliconExe
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $repo
try {
    $pythonBin = (Resolve-Path $Python).Path
    $historyDir = (Resolve-Path $History).Path
    $root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Study)
    if (Test-Path -LiteralPath $root) { throw "Choose a new study directory: $root" }

    function Invoke-Lab {
        & $pythonBin -X utf8 @args
        if ($LASTEXITCODE -ne 0) { throw "V1.2 study command returned $LASTEXITCODE." }
    }

    Invoke-Lab tools/structure_v12_oracle.py dev $root --artifacts (Split-Path $historyDir)
    Invoke-Lab tools/structure_v12_study.py dev $root --history $historyDir
    Invoke-Lab tools/structure_v12_quality.py freeze $root --history $historyDir --dev-directory dev
    Invoke-Lab tools/structure_v12_study.py regression $root --history $historyDir
    Invoke-Lab tools/structure_v12_soak.py $root --history $historyDir
    Invoke-Lab tools/structure_v12_study.py diagnostics $root --history $historyDir
    Invoke-Lab tools/structure_v12_study.py parity $root --history $historyDir
    Invoke-Lab tools/structure_v12_oracle.py holdout $root --artifacts (Split-Path $historyDir)
    Invoke-Lab tools/structure_v12_optics.py $root --history $historyDir
    Invoke-Lab tools/structure_v12_references.py $root --history $historyDir
    if ($HeliconExe) {
        Invoke-Lab tools/structure_v12_optics.py $root --history $historyDir --helicon-coverage $HeliconExe
        Invoke-Lab tools/structure_v12_verify.py $root --history $historyDir --helicon $HeliconExe
    } else {
        Invoke-Lab tools/structure_v12_verify.py $root --history $historyDir
    }
    Invoke-Lab tools/structure_v12_quality.py regression $root --history $historyDir
    Invoke-Lab tools/structure_v12_diagnostics.py $root --history $historyDir
    Invoke-Lab tools/structure_v12_report.py $root "$root/report" --history $historyDir
} finally {
    Pop-Location
}
