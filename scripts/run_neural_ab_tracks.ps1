param(
    [string]$Output = 'runs/verification/neural-ab-tracks-20261124',
    [switch]$Preflight,
    [switch]$PrecheckOnly,
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
if ($PrecheckOnly) {
    & $parkingPython -m unittest tests.test_neural_ab_tracks
    if ($LASTEXITCODE -ne 0) { throw 'Tracks tests failed' }
    & $parkingPython .agents/skills/spec-driven-change/scripts/check_spec.py spec/neural_ab_tracks.md
    if ($LASTEXITCODE -ne 0) { throw 'Tracks Spec failed' }
    Write-Output 'PRECHECK PASSED; no job started'
    exit 0
}
if (-not $Resume) {
    if (Test-Path -LiteralPath $Output) { throw 'Output exists; do not overwrite' }
    if ($Preflight) {
        & $parkingPython -u -m experiments.neural_ab_tracks init --output $Output --preflight --seconds 180
    } else {
        & $parkingPython -u -m experiments.neural_ab_tracks init --output $Output --seconds 1500
    }
    if ($LASTEXITCODE -ne 0) { throw 'Track init failed' }
}
foreach ($stage in @('run','audit','summarize')) {
    $stageLog = Join-Path $Output ($stage + '.log')
    & $parkingPython -u -m experiments.neural_ab_tracks $stage --output $Output *>> $stageLog
    if ($LASTEXITCODE -ne 0) { throw "Track $stage failed; inspect $stageLog" }
}
Write-Output ('COMPLETED: ' + (Join-Path $Output 'decision.json'))
