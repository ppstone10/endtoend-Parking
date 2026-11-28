param(
    [string]$Output = 'runs/verification/neural-dynamic-calibration-20261124',
    [switch]$PrecheckOnly,
    [string]$CarryActivityFrom
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
if ($PrecheckOnly) {
    & $parkingPython -X utf8 -m unittest tests.test_dynamic_event tests.test_neural_exploration
    if ($LASTEXITCODE -ne 0) { throw 'Exploration tests failed' }
    & $parkingPython -X utf8 .agents/skills/spec-driven-change/scripts/check_spec.py spec/neural_dynamic_calibration.md
    if ($LASTEXITCODE -ne 0) { throw 'Exploration Spec failed' }
    exit 0
}
if (Test-Path -LiteralPath $Output) { throw 'Output exists; do not overwrite or resume without identity review' }
if ($CarryActivityFrom) {
    & $parkingPython -u -X utf8 -m experiments.neural_exploration run --output $Output --carry-activity-from $CarryActivityFrom
} else {
    & $parkingPython -u -X utf8 -m experiments.neural_exploration run --output $Output
}
if ($LASTEXITCODE -ne 0) { throw 'Exploration stopped; inspect activity.json/error.json and stage logs' }
