param(
    [string]$Output = 'runs/verification/neural-ab-scheduled-20261124',
    [switch]$Preflight,
    [switch]$PrecheckOnly
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
if ($PrecheckOnly) {
    & $parkingPython -X utf8 -m unittest tests.test_parking_episode tests.test_neural_ab_scheduler
    if ($LASTEXITCODE -ne 0) { throw 'Scheduler tests failed' }
    & $parkingPython -X utf8 .agents/skills/spec-driven-change/scripts/check_spec.py spec/neural_ab_scheduling.md
    if ($LASTEXITCODE -ne 0) { throw 'Scheduler Spec failed' }
    exit 0
}
if (Test-Path -LiteralPath $Output) { throw 'Output exists; choose a new directory' }
if ($Preflight) {
    & $parkingPython -u -X utf8 -m experiments.neural_ab_scheduler --output $Output --preflight
} else {
    & $parkingPython -u -X utf8 -m experiments.neural_ab_scheduler --output $Output
}
if ($LASTEXITCODE -ne 0) { throw 'Scheduler stopped; inspect independent logs and error.json' }
