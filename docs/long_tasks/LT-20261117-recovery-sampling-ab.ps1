$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'D:\program\endtoend Parking'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
$parkingPreflight = 'runs/verification/recovery-sampling-preflight-20261117/report.json'
$parkingLogRoot = 'runs/training/recovery-sampling-ab-20261117-logs'
New-Item -ItemType Directory -Path $parkingLogRoot -Force | Out-Null
foreach ($parkingArm in @('control', 'repaired')) {
    $parkingLog = Join-Path $parkingLogRoot ($parkingArm + '.log')
    if (Test-Path -LiteralPath $parkingLog) { throw "Log already exists: $parkingLog" }
    Write-Host "Starting $parkingArm. Batch progress appears every 100 training batches."
    $ErrorActionPreference = 'Continue'
    & $parkingPython -u scripts/train_recovery_sampling.py --arm $parkingArm --preflight $parkingPreflight 2>&1 | Tee-Object -FilePath $parkingLog
    $parkingExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($parkingExit -ne 0) { throw "Training failed: $parkingArm, exit=$parkingExit. Preserve outputs for review." }
}
Write-Host 'Both arms finished. Return reports and logs for review; no evaluation or deployment was started.'
