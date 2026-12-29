param(
    [ValidateSet('pilot','full')][string]$Mode = 'pilot',
    [int]$Concurrency = 4,
    [int]$BatchSize = 0,
    [int]$Rpm = 30,
    [int]$Tpm = 45000,
    [switch]$PlanOnly,
    [switch]$ConfirmFullRun
)
$ErrorActionPreference = 'Stop'
if ($BatchSize -eq 0) { $BatchSize = if ($Mode -eq 'pilot') { 5 } else { 50 } }
if ($Mode -eq 'full' -and -not $ConfirmFullRun) { throw 'Explicit full-run confirmation is required after reviewing the pilot.' }
if (-not $env:SILICONFLOW_API_KEY) {
    $env:SILICONFLOW_API_KEY = [Environment]::GetEnvironmentVariable('SILICONFLOW_API_KEY','User')
}
if (-not $PlanOnly -and -not $env:SILICONFLOW_API_KEY) { throw 'SILICONFLOW_API_KEY is absent.' }
$ragTaskPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$ragTaskArguments = @('-B', (Join-Path $PSScriptRoot 'run_predictions.py'), '--mode', $Mode,
    '--concurrency', $Concurrency, '--batch-size', $BatchSize, '--rpm', $Rpm, '--tpm', $Tpm)
if ($PlanOnly) { $ragTaskArguments += '--plan-only' }
if ($ConfirmFullRun) { $ragTaskArguments += '--confirm-full-run' }
& $ragTaskPython @ragTaskArguments
exit $LASTEXITCODE
