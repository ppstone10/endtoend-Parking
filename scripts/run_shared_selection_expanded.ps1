param(
    [ValidateSet('prepare','preflight','collect')]
    [string]$Mode = 'prepare',
    [string]$Output = 'runs/verification/shared-selection-expanded-20261124',
    [string]$Source = 'runs/verification/neural-dynamic-calibration-v2-20261124',
    [string]$ActivitySource = 'runs/verification/neural-dynamic-retention-20261124/activity.json'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
if ($Mode -eq 'prepare') {
    & $parkingPython -u -X utf8 -m experiments.shared_selection_expanded prepare --output $Output --source $Source
} elseif ($Mode -eq 'preflight') {
    & $parkingPython -u -X utf8 -m experiments.shared_selection_expanded preflight --output $Output --activity-source $ActivitySource
} else {
    & $parkingPython -u -X utf8 -m experiments.shared_selection_expanded collect --output $Output
}
if ($LASTEXITCODE -ne 0) { throw 'Expanded bank stage stopped; preserve units and inspect logs' }
