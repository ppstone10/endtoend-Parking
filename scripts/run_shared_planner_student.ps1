param(
    [string]$SelectionRoot = 'runs/verification/shared-neural-ablation-20261122',
    [string]$OutputRoot = 'runs/verification/shared-neural-student-stratified-20261123',
    [int]$PerScene = 16,
    [int]$CoordinateEpochs = 8,
    [int]$ScoreEpochs = 6,
    [int]$BatchSize = 4,
    [int]$BankSeconds = 10800,
    [int]$FitSeconds = 10800,
    [int]$EvaluationSeconds = 10800,
    [switch]$PrecheckOnly,
    [switch]$Resume
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
if ($PerScene -lt 1 -or $PerScene -gt 64 -or $CoordinateEpochs -lt 1 -or $ScoreEpochs -lt 1 -or $BatchSize -lt 1) {
    throw '场景数、epochs或batch参数不合法'
}
foreach ($seconds in @($BankSeconds, $FitSeconds, $EvaluationSeconds)) {
    if ($seconds -lt 1 -or $seconds -gt 86400) { throw '活动预算须为1..86400秒' }
}

function Invoke-ParkingPython([string[]]$PythonArguments) {
    & $parkingPython @PythonArguments
    if ($LASTEXITCODE -ne 0) { throw ('阶段失败，保留产物，先诊断后显式恢复：' + ($PythonArguments -join ' ')) }
}

function Get-ResumeArguments([string]$Directory) {
    if ($Resume -and (Test-Path -LiteralPath (Join-Path $Directory 'plan.json'))) { return @('--resume') }
    return @()
}

function Assert-InternalGate([string]$Directory) {
    $report = Get-Content -LiteralPath (Join-Path $Directory 'report.json') -Raw | ConvertFrom-Json
    if ($report.status -ne 'completed' -or -not $report.internal_gate_passed) {
        throw "内部筛选未通过，停止后续阶段：$Directory"
    }
}

function Invoke-BankStage([string]$Directory, [string]$Kind, [string]$Phase, [string[]]$SourceArguments, [string]$Checkpoint = '') {
    $checkArguments = @('-m', 'training.shared_planner_fit', 'check', '--bank', $Directory, '--phase', $Phase)
    if ($Checkpoint) { $checkArguments += @('--checkpoint', $Checkpoint) }
    if ($Resume -and (Test-Path -LiteralPath (Join-Path $Directory 'independent-review.json'))) {
        # check核验源码、plan/report及每个已审核单元摘要，不仅看文件存在。
        Invoke-ParkingPython $checkArguments
        return
    }
    $collectArguments = @('-m', 'experiments.shared_planner_bank', 'collect', '--kind', $Kind,
        '--output', $Directory, '--per-scene', [string]$PerScene, '--seconds', [string]$BankSeconds) + $SourceArguments
    $collectArguments += @(Get-ResumeArguments $Directory)
    Invoke-ParkingPython $collectArguments
    Invoke-ParkingPython @('-m', 'experiments.shared_planner_bank', 'audit', '--output', $Directory)
    Invoke-ParkingPython $checkArguments
}

Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath $parkingPython -PathType Leaf)) { throw '缺少指定conda Python' }
    $panelJson = Invoke-ParkingPython @('-m', 'experiments.shared_planner_bank', 'panel', '--per-scene', [string]$PerScene)
    $trainingPanel = $panelJson | ConvertFrom-Json
    Invoke-ParkingPython @('-m', 'experiments.shared_planner_ablation', 'prune', '--output', $SelectionRoot)
    $selectionPath = (Resolve-Path -LiteralPath $SelectionRoot).Path
    $selection = Get-Content -LiteralPath (Join-Path $selectionPath 'pruning-review.json') -Raw | ConvertFrom-Json
    $sourceFiles = @('scripts/run_shared_planner_student.ps1', 'experiments/shared_planner_bank.py',
        'experiments/shared_planner_execution.py', 'experiments/shared_planner_evaluation.py',
        'experiments/shared_planner_labels.py',
        'training/shared_planner_data.py', 'training/shared_planner_fit.py',
        'model/shared_planner.py', 'model/shared_decoder.py')
    $hashes = [ordered]@{}
    foreach ($sourceFile in $sourceFiles) {
        if (-not (Test-Path -LiteralPath $sourceFile -PathType Leaf)) { throw "入口缺失：$sourceFile" }
        $resolved = (Resolve-Path -LiteralPath $sourceFile).Path
        $hashes[$resolved] = (Get-FileHash -LiteralPath $resolved -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $reviewPath = Join-Path $selectionPath 'pruning-review.json'
    $pipelinePlan = [ordered]@{
        schema = 'shared-planner-student-pipeline-v2'
        selection = $selectionPath
        selection_sha256 = (Get-FileHash -LiteralPath $reviewPath -Algorithm SHA256).Hash.ToLowerInvariant()
        head_names = @($selection.approved_arm_names)
        per_scene = $PerScene
        training_panel = $trainingPanel
        teacher_target = 'goal_prefix'
        coordinate_epochs = $CoordinateEpochs
        score_epochs = $ScoreEpochs
        batch_size = $BatchSize
        bank_seconds = $BankSeconds
        fit_seconds = $FitSeconds
        evaluation_seconds = $EvaluationSeconds
        coordinate_lr = 0.0001
        score_lr = 0.001
        seed = 20261122
        code_sha256 = $hashes
    }
    if ($PrecheckOnly) {
        Write-Output ($pipelinePlan | ConvertTo-Json -Depth 12)
        return
    }
    if ((Test-Path -LiteralPath $OutputRoot) -and -not $Resume) { throw '输出已存在，换目录或显式-Resume' }
    New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null
    $OutputRoot = (Resolve-Path -LiteralPath $OutputRoot).Path
    $pipelinePath = Join-Path $OutputRoot 'pipeline-plan.json'
    $planText = $pipelinePlan | ConvertTo-Json -Depth 12
    if (Test-Path -LiteralPath $pipelinePath) {
        if ([System.IO.File]::ReadAllText((Resolve-Path -LiteralPath $pipelinePath).Path) -ne $planText) {
            throw '恢复管线参数、代码或最终组合变化，拒绝覆盖'
        }
    }
    else {
        [System.IO.File]::WriteAllText([System.IO.Path]::GetFullPath($pipelinePath), $planText,
                                       [System.Text.UTF8Encoding]::new($false))
    }
    Start-Transcript -LiteralPath (Join-Path $OutputRoot ('console-' + [guid]::NewGuid().ToString('N') + '.log')) | Out-Null
    try {
        $teacherBank = Join-Path $OutputRoot 'teacher-bank'
        $coordinates = Join-Path $OutputRoot 'coordinates'
        $coordinateModel = Join-Path $coordinates 'candidate.pt'
        $studentBank = Join-Path $OutputRoot 'student-bank'
        $score = Join-Path $OutputRoot 'score'
        $studentModel = Join-Path $score 'candidate.pt'
        $preflight = Join-Path $OutputRoot 'student-preflight'
        $evaluation = Join-Path $OutputRoot 'student-evaluation'

        Invoke-BankStage $teacherBank 'teacher' 'coordinates' @('--selection', $selectionPath, '--teacher-target', 'goal_prefix')
        $fitArguments = @('-m', 'training.shared_planner_fit', 'fit', '--phase', 'coordinates',
            '--bank', $teacherBank, '--output', $coordinates, '--epochs', [string]$CoordinateEpochs,
            '--batch-size', [string]$BatchSize, '--learning-rate', '0.0001', '--seconds', [string]$FitSeconds)
        Invoke-ParkingPython ($fitArguments + @(Get-ResumeArguments $coordinates))
        Assert-InternalGate $coordinates

        Invoke-BankStage $studentBank 'student' 'score' @('--checkpoint', $coordinateModel) $coordinateModel
        $fitArguments = @('-m', 'training.shared_planner_fit', 'fit', '--phase', 'score',
            '--bank', $studentBank, '--checkpoint', $coordinateModel, '--output', $score,
            '--epochs', [string]$ScoreEpochs, '--batch-size', [string]$BatchSize,
            '--learning-rate', '0.001', '--seconds', [string]$FitSeconds)
        Invoke-ParkingPython ($fitArguments + @(Get-ResumeArguments $score))
        Assert-InternalGate $score

        foreach ($stage in @(@{ directory = $preflight; short = $true }, @{ directory = $evaluation; short = $false })) {
            $stageSeconds = if ($stage.short) { '180' } else { [string]$EvaluationSeconds }
            $evaluationArguments = @('-m', 'experiments.shared_planner_evaluation', 'run',
                '--output', $stage.directory, '--checkpoint', $studentModel, '--seconds', $stageSeconds)
            if ($stage.short) { $evaluationArguments += '--preflight' }
            Invoke-ParkingPython ($evaluationArguments + @(Get-ResumeArguments $stage.directory))
            $auditArguments = @('-m', 'experiments.shared_planner_evaluation', 'audit',
                '--output', $stage.directory, '--seconds', $stageSeconds)
            if ($Resume -and (Test-Path -LiteralPath (Join-Path $stage.directory 'audit/plan.json'))) { $auditArguments += '--resume' }
            Invoke-ParkingPython $auditArguments
        }
        Write-Host '管线完成；请反馈各银行/训练/评测报告与独立审计。完成不自动代表学生达标。'
    }
    finally { Stop-Transcript | Out-Null }
}
finally { Pop-Location }
