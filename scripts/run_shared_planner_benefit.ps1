param(
    [string]$Output = 'runs/verification/shared-planner-benefit-20261123',
    [switch]$Resume,
    [switch]$PrecheckOnly
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
$required = @(
    $parkingPython,
    'experiments/shared_planner_benefit.py',
    'experiments/shared_planner_benefit_io.py',
    'spec/shared_planner_benefit.md',
    'runs/verification/shared-neural-student-stratified-20261123/coordinates/candidate.pt',
    'runs/verification/shared-score-factorial-20261123/prefix-rank/candidate.pt',
    'runs/verification/shared-neural-ablation-20261122/drop-position_short/report.json'
)
foreach ($item in $required) {
    if (-not (Test-Path -LiteralPath $item -PathType Leaf)) { throw "Missing input: $item" }
}
if ($PrecheckOnly) {
    & $parkingPython -m unittest tests.test_shared_planner_benefit tests.test_shared_planner_benefit_io tests.test_shared_planner_execution
    if ($LASTEXITCODE -ne 0) { throw 'Precheck tests failed' }
    & $parkingPython .agents/skills/spec-driven-change/scripts/check_spec.py spec/shared_planner_benefit.md spec/shared_neural_planner.md
    if ($LASTEXITCODE -ne 0) { throw 'Spec validation failed' }
    Write-Output 'PRECHECK PASSED; no formal job started'
    exit 0
}
if ($Resume) {
    if (-not (Test-Path -LiteralPath (Join-Path $Output 'plan.json') -PathType Leaf)) { throw 'Resume requires an existing plan' }
} else {
    if (Test-Path -LiteralPath $Output) { throw 'Output exists; never overwrite existing artifacts' }
    & $parkingPython -m experiments.shared_planner_benefit init --output $Output
    if ($LASTEXITCODE -ne 0) { throw 'Frozen plan preparation failed' }
}
foreach ($stage in @('run', 'audit', 'summarize')) {
    $stageLog = Join-Path $Output ($stage + '.log')
    & $parkingPython -u -m experiments.shared_planner_benefit_io $stage --output $Output *>> $stageLog
    if ($LASTEXITCODE -ne 0) { throw "Stage $stage failed; inspect $stageLog; no automatic retry" }
}
Write-Output ('COMPLETED: ' + (Join-Path $Output 'decision.json'))
