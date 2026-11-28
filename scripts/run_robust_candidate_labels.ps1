param(
    [ValidateSet('prepare', 'preflight', 'inspect', 'run')][string]$Mode = 'prepare',
    [string]$Root = 'runs/verification/robust-candidate-labels-20261125',
    [switch]$Authorized
)
$ErrorActionPreference = 'Stop'
$taskPython = 'D:\conda\envs\endtoend-parking\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) { throw '缺少指定 conda 环境 endtoend-parking' }
if ($Mode -eq 'run' -and -not $Authorized) { throw '正式小时级作业需用户明确针对本次授权，或由用户本人显式执行 -Authorized。' }
$taskArgs = @('-X', 'utf8', '-u', '-m', 'experiments.robust_candidate_labels', $Mode, '--root', $Root)
if ($Authorized) { $taskArgs += '--authorized' }
& $taskPython @taskArgs
if ($LASTEXITCODE -ne 0) { throw "robust_candidate_labels 退出码 $LASTEXITCODE" }
