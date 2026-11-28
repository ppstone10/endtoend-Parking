param([string]$Output = 'runs/verification/shared-planner-benefit-20261123')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
if (-not (Test-Path -LiteralPath (Join-Path $Output 'plan.json') -PathType Leaf)) {
    throw 'Only resume an existing frozen benefit plan; this script never initializes a new study'
}
foreach ($stage in @('run','audit','summarize')) {
    $stageLog = Join-Path $Output ($stage + '.log')
    & $parkingPython -u -m experiments.shared_planner_benefit_io $stage --output $Output *>> $stageLog
    if ($LASTEXITCODE -ne 0) { throw "Stage $stage failed; inspect $stageLog; no automatic job retry" }
}
Write-Output ('COMPLETED: ' + (Join-Path $Output 'decision.json'))
