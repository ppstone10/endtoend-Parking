param(
    [ValidateSet('prepare','preflight','run')][string]$Mode = 'prepare',
    [string]$Root = 'runs/verification/candidate-score-growth-20261125'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& 'D:\conda\envs\endtoend-parking\python.exe' -u -X utf8 -m experiments.candidate_score_growth $Mode --root $Root
if ($LASTEXITCODE -ne 0) { throw 'Growth pipeline stopped; preserve output and inspect errors before recovery' }
