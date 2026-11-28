param(
    [string]$OutputRoot = 'runs/verification/shared-neural-ablation-20261122',
    [switch]$Resume,
    [switch]$PrecheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
if (-not (Test-Path -LiteralPath $parkingPython -PathType Leaf)) {
    throw "缺少指定conda Python：$parkingPython"
}
Push-Location -LiteralPath $projectRoot
try {
    & $parkingPython -m experiments.shared_planner_ablation check
    if ($LASTEXITCODE -ne 0) { throw '阶段1身份预检失败' }
    if ($PrecheckOnly) { return }
    if ((Test-Path -LiteralPath $OutputRoot) -and -not $Resume) {
        throw '输出目录已存在；新任务换目录，原任务显式使用-Resume'
    }
    New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null
    $transcript = Join-Path $OutputRoot ('console-' + [guid]::NewGuid().ToString('N') + '.log')
    Start-Transcript -LiteralPath $transcript | Out-Null
    try {
        $variants = @('full', 'drop-reflection', 'drop-position_short', 'drop-continued',
                      'drop-no_position', 'position-only')
        foreach ($variant in $variants) {
            $variantOutput = Join-Path $OutputRoot $variant
            $runArgs = @('-m', 'experiments.shared_planner_ablation', 'run',
                         '--output', $variantOutput, '--variant', $variant, '--seconds', '10800')
            if ($Resume -and (Test-Path -LiteralPath (Join-Path $variantOutput 'plan.json'))) {
                $runArgs += '--resume'
            }
            & $parkingPython @runArgs
            if ($LASTEXITCODE -ne 0) { throw "阶段1中断：$variant；保留完成单元，先诊断后恢复" }
            & $parkingPython -m experiments.shared_planner_ablation audit --output $variantOutput
            if ($LASTEXITCODE -ne 0) { throw "阶段1审计失败：$variant" }
        }
        # 输出的是实测组合建议，绝不自动启动训练或未经测量的联合删除。
        & $parkingPython -m experiments.shared_planner_ablation prune --output $OutputRoot
        if ($LASTEXITCODE -ne 0) { throw '阶段2候选建议生成失败' }
        Write-Host '六组1800回合完成。请反馈pruning-review.json、各组report/plan/independent-review及日志。'
    }
    finally { Stop-Transcript | Out-Null }
}
finally { Pop-Location }
