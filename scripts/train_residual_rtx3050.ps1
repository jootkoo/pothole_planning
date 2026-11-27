<#
.SYNOPSIS
Runs fresh PotNet residual training on CUDA and audits the best checkpoint.
.EXAMPLE
.\scripts\train_residual_rtx3050.ps1 -Epochs 20
#>
[CmdletBinding()]
param(
    [ValidateRange(1, 2147483647)]
    [int]$Epochs = 20,
    [string]$DataRoot = 'potmix-dataset/pothole-mix',
    [string]$Output,
    [string]$Python = '.venv/Scripts/python.exe',
    [ValidateRange(0, 2147483647)]
    [int]$Workers = 2
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $pythonPath = (Resolve-Path -LiteralPath $Python).Path
    if (-not $Output) {
        $runStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
        $Output = "runs/residual_full_256_$runStamp"
    }
    if (-not (Test-Path -LiteralPath 'reports/residual_rtx3050/evaluate_checkpoint.py' -PathType Leaf)) {
        throw 'The checkpoint audit helper is missing from reports/residual_rtx3050.'
    }

    $trainingArgs = @(
        '--mode', 'train', '--decoder-mode', 'residual', '--device', 'cuda',
        '--data-root', $DataRoot, '--output', $Output,
        '--height', '256', '--width', '256', '--batch-size', '4',
        '--dropout-after-conv3', '0.2', '--dropout-after-conv5', '0.3',
        '--lr', '0.001', '--dice-weight', '1', '--seed', '0',
        '--workers', "$Workers", '--epochs', "$Epochs"
    )
    & $pythonPath -m scripts.train_segmentation @trainingArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Training exited with code $LASTEXITCODE. See $Output for run files."
    }

    $bestCheckpoint = Join-Path $Output 'best.pt'
    $auditOutput = Join-Path $Output 'audit'
    & $pythonPath -m reports.residual_rtx3050.evaluate_checkpoint --checkpoint $bestCheckpoint --device cuda --output $auditOutput
    if ($LASTEXITCODE -ne 0) {
        throw "Checkpoint audit exited with code $LASTEXITCODE. See $Output for run files."
    }

    Write-Host "Training and audit saved to $((Resolve-Path -LiteralPath $Output).Path)"
}
finally {
    Pop-Location
}
