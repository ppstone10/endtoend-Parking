param(
    [string]$Source = 'runs/verification/shared-selection-expanded-20261124',
    [string]$Output = 'runs/verification/shared-rolling-score-20261124',
    [string]$PriorPreflight = ''
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$parkingStudyArguments = @('--source', $Source, '--output', $Output)
if ($PriorPreflight) { $parkingStudyArguments += @('--prior-preflight', $PriorPreflight) }
& 'D:\conda\envs\endtoend-parking\python.exe' -u -X utf8 -m experiments.rolling_score_study @parkingStudyArguments
if ($LASTEXITCODE -ne 0) { throw 'Rolling score study stopped; inspect preserved error and execution files' }
