param([string]$Output = 'runs/verification/candidate-sequence-exploration-20261125')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& 'D:\conda\envs\endtoend-parking\python.exe' -u -X utf8 -m experiments.candidate_sequence_study --output $Output
if ($LASTEXITCODE -ne 0) { throw 'Candidate sequence study stopped; preserve error and execution records' }
