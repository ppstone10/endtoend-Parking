param(
    [string]$OriginalRoot = 'runs/verification/shared-neural-student-stratified-20261123',
    [string]$StudyRoot = 'runs/verification/shared-score-factorial-20261123',
    [string]$OutputRoot = 'runs/verification/shared-neural-three-step-20261123',
    [int]$BankSeconds = 7200,
    [int]$EvaluationSeconds = 10800,
    [switch]$PrecheckOnly,
    [switch]$Resume
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
function Invoke-NeuralPython([string[]]$Arguments) {
    & $parkingPython @Arguments
    if ($LASTEXITCODE -ne 0) { throw ('阶段异常，保留产物并先诊断：' + ($Arguments -join ' ')) }
}
function Read-Stage([string]$Directory) { return (Get-Content -LiteralPath (Join-Path $Directory 'report.json') -Raw | ConvertFrom-Json) }
function Resume-Arguments([string]$Directory) {
    if ($Resume -and (Test-Path -LiteralPath (Join-Path $Directory 'plan.json'))) { return @('--resume') }
    return @()
}
function Check-Checkpoint([string]$Directory) {
    $r = Read-Stage $Directory
    if ($r.status -ne 'completed') { throw "拟合未完成：$Directory" }
    if ($r.PSObject.Properties.Name -contains 'candidate_sha256') {
        if ((Get-FileHash -LiteralPath (Join-Path $Directory 'candidate.pt') -Algorithm SHA256).Hash.ToLowerInvariant() -ne $r.candidate_sha256) { throw '拟合检查点SHA变化' }
    }
    return $r
}
Push-Location -LiteralPath $projectRoot
try {
    if ($BankSeconds -lt 1 -or $BankSeconds -gt 14400 -or $EvaluationSeconds -lt 1 -or $EvaluationSeconds -gt 14400) { throw '预算须1..14400秒' }
    $original = (Resolve-Path -LiteralPath $OriginalRoot).Path
    $study = (Resolve-Path -LiteralPath $StudyRoot).Path
    $sourceBank = Join-Path $original 'student-bank'
    $originalCoordinates = Join-Path $original 'coordinates/candidate.pt'
    $studyPlan = Get-Content -LiteralPath (Join-Path $study 'plan.json') -Raw | ConvertFrom-Json
    if ((Resolve-Path -LiteralPath $studyPlan.bank).Path -ne (Resolve-Path -LiteralPath $sourceBank).Path -or
        (Resolve-Path -LiteralPath $studyPlan.checkpoint).Path -ne (Resolve-Path -LiteralPath $originalCoordinates).Path) { throw '四组研究与原始银行/轨迹模型不属于同一任务' }
    $studyReport = Read-Stage $study
    if ($studyReport.status -ne 'completed' -or -not $studyReport.baseline_reproduced -or $studyReport.selected_arm -ne 'prefix-rank') { throw '预先选定的四组开发结论不一致' }
    $originalPolicy = Join-Path $study 'prefix-rank/candidate.pt'
    $selectedArm = @($studyReport.arms | Where-Object { $_.arm -eq 'prefix-rank' })[0]
    if ((Get-FileHash -LiteralPath $originalPolicy -Algorithm SHA256).Hash.ToLowerInvariant() -ne $selectedArm.candidate_sha256) { throw '开发模型SHA变化' }
    $panel = (Invoke-NeuralPython @('-m','experiments.shared_score_validation','panel','--source-bank',$sourceBank)) | ConvertFrom-Json
    $files = @('scripts/run_shared_neural_three_steps.ps1','model/shared_planner.py','model/shared_planner_scoring.py',
        'experiments/shared_score_study.py','experiments/shared_failure_analysis.py','experiments/shared_stop_repair_bank.py',
        'experiments/shared_score_validation.py','experiments/shared_planner_evaluation.py','experiments/shared_planner_bank.py',
        'experiments/shared_planner_execution.py','training/shared_score_objective.py','training/shared_stop_features.py',
        'training/shared_stop_repair.py','training/shared_score_refit.py','training/shared_planner_fit.py')
    $hashes = [ordered]@{}
    foreach ($file in $files) {
        $path = (Resolve-Path -LiteralPath $file).Path
        $hashes[$path] = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $plan = [ordered]@{ schema='shared-neural-three-step-v1'; source_bank=$sourceBank; coordinates=$originalCoordinates;
        development_policy=$originalPolicy; study_report_sha256=(Get-FileHash -LiteralPath (Join-Path $study 'report.json') -Algorithm SHA256).Hash.ToLowerInvariant();
        independent_panel=$panel; code_sha256=$hashes; bank_seconds=$BankSeconds; evaluation_seconds=$EvaluationSeconds;
        stop_epochs=8; stop_lr=0.0001; stop_anchor_weight=0.1; score_epochs=6; score_lr=0.001; rank_margin=0.1; rank_weight=1.0;
        selection='try stop repair and fixed prefix-rank refit; on development failure use frozen original prefix-rank; never switch after independent results';
        small_gate='21 complete episodes, arrival>70%, collision<10%, S4/S8 each >=2 arrivals and zero collision' }
    if ($PrecheckOnly) { $plan | ConvertTo-Json -Depth 14; return }
    if ((Test-Path -LiteralPath $OutputRoot) -and -not $Resume) { throw '根输出已存在，显式Resume或新目录' }
    New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null
    $OutputRoot = (Resolve-Path -LiteralPath $OutputRoot).Path
    $planPath = Join-Path $OutputRoot 'pipeline-plan.json'
    $planText = $plan | ConvertTo-Json -Depth 14
    if (Test-Path -LiteralPath $planPath) {
        if ([System.IO.File]::ReadAllText($planPath) -ne $planText) { throw '管线恢复身份变化' }
    } else { [System.IO.File]::WriteAllText($planPath,$planText,[System.Text.UTF8Encoding]::new($false)) }
    Start-Transcript -LiteralPath (Join-Path $OutputRoot ('console-'+[guid]::NewGuid().ToString('N')+'.log')) | Out-Null
    try {
        $repairBank = Join-Path $OutputRoot 'stop-repair-bank'
        $stopFit = Join-Path $OutputRoot 'stop-fit'
        Invoke-NeuralPython (@('-m','experiments.shared_stop_repair_bank','collect','--bank',$sourceBank,'--checkpoint',$originalCoordinates,'--output',$repairBank,'--seconds',[string]$BankSeconds) + @(Resume-Arguments $repairBank))
        Invoke-NeuralPython @('-m','experiments.shared_stop_repair_bank','audit','--output',$repairBank)
        $coordinates = $originalCoordinates; $policy = $originalPolicy; $reason = 'stop repair has insufficient certified parents'
        if ((Read-Stage $repairBank).eligible_parents -ge 8) {
            if (-not (Test-Path -LiteralPath (Join-Path $stopFit 'report.json'))) {
                Invoke-NeuralPython @('-m','training.shared_stop_repair','--repair-bank',$repairBank,'--output',$stopFit,'--epochs','8','--seconds','1800')
            }
            $fitReport = Check-Checkpoint $stopFit
            $reason = 'stop repair failed protected native-goal gate'
            if ($fitReport.development_gate_passed) {
                $repairedCoordinates = Join-Path $stopFit 'candidate.pt'
                $relabel = Join-Path $OutputRoot 'relabelled-student-bank'
                Invoke-NeuralPython (@('-m','experiments.shared_planner_bank','collect','--kind','student','--checkpoint',$repairedCoordinates,'--output',$relabel,'--per-scene','16','--seconds',[string]$BankSeconds) + @(Resume-Arguments $relabel))
                Invoke-NeuralPython @('-m','experiments.shared_planner_bank','audit','--output',$relabel)
                $refit = Join-Path $OutputRoot 'score-refit'
                if (-not (Test-Path -LiteralPath (Join-Path $refit 'report.json'))) {
                    Invoke-NeuralPython @('-m','training.shared_score_refit','--bank',$relabel,'--checkpoint',$repairedCoordinates,'--output',$refit,'--seconds','1800')
                }
                $refitReport = Check-Checkpoint $refit
                $reason = 'repaired trajectories passed but refitted score failed development gate'
                if ($refitReport.development_gate_passed) { $coordinates=$repairedCoordinates; $policy=Join-Path $refit 'candidate.pt'; $reason='stop repair and fixed scoring both passed development' }
            }
        }
        $decision = [ordered]@{coordinates=$coordinates; policy=$policy; reason=$reason; frozen_before_independent=$true}
        $decisionPath = Join-Path $OutputRoot 'selected-model.json'; $decisionText = $decision | ConvertTo-Json
        if (Test-Path -LiteralPath $decisionPath) {
            if ([System.IO.File]::ReadAllText($decisionPath) -ne $decisionText) { throw '独立验收前选型发生变化' }
        } else { [System.IO.File]::WriteAllText($decisionPath,$decisionText,[System.Text.UTF8Encoding]::new($false)) }
        $independent = Join-Path $OutputRoot 'independent-score'
        Invoke-NeuralPython (@('-m','experiments.shared_score_validation','collect','--source-bank',$sourceBank,'--coordinates',$coordinates,'--checkpoint',$policy,'--output',$independent,'--seconds',[string]$BankSeconds) + @(Resume-Arguments $independent))
        Invoke-NeuralPython @('-m','experiments.shared_score_validation','audit','--output',$independent)
        Invoke-NeuralPython @('-m','experiments.shared_score_validation','accept','--output',$independent)
        $acceptance = Get-Content -LiteralPath (Join-Path $independent 'acceptance.json') -Raw | ConvertFrom-Json
        if (-not $acceptance.independent_gate_passed) { throw '独立评分验收失败；不得换另一个模型继续使用这批验证任务' }
        $acceptedModel = Join-Path $independent 'accepted.pt'
        foreach ($name in @('small-closed-loop','full-closed-loop')) {
            $directory = Join-Path $OutputRoot $name
            $arguments = @('-m','experiments.shared_score_validation','closed','--checkpoint',$acceptedModel,'--output',$directory,'--seconds',[string]$EvaluationSeconds)
            if ($name -eq 'small-closed-loop') { $arguments += '--small' }
            Invoke-NeuralPython ($arguments + @(Resume-Arguments $directory))
            $auditArguments = @('-m','experiments.shared_score_validation','audit-closed','--output',$directory,'--seconds',[string]$EvaluationSeconds)
            if ($Resume -and (Test-Path -LiteralPath (Join-Path $directory 'audit/plan.json'))) { $auditArguments += '--resume' }
            Invoke-NeuralPython $auditArguments
            if ($name -eq 'small-closed-loop') {
                $small = Read-Stage $directory
                if ($small.count -ne 21 -or $small.success_rate -le 0.7 -or $small.collision_rate -ge 0.1) { throw '完整21回合小批全局门槛未过' }
                foreach ($scene in $small.by_scene.PSObject.Properties) {
                    if ($scene.Name -like 'S4_*' -or $scene.Name -like 'S8_*') {
                        if ($scene.Value.count -ne 3 -or $scene.Value.success -lt 2 -or $scene.Value.collision -ne 0) { throw '完整小批困难区域门槛未过' }
                    }
                }
            }
        }
        Write-Host '全部执行结束；完整300及审核结果才用于学生指标，不自动声称达标。'
    } finally { Stop-Transcript | Out-Null }
} finally { Pop-Location }
