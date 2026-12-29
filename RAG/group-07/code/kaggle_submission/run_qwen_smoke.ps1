param([string]$QuestionId = '0')
$ErrorActionPreference = 'Stop'
$qwenTaskInherited = [bool]$env:SILICONFLOW_API_KEY
$qwenTaskUserPresent = [bool][Environment]::GetEnvironmentVariable('SILICONFLOW_API_KEY', 'User')
[PSCustomObject]@{
    InheritedProcessKeyPresent = $qwenTaskInherited
    UserKeyPresent = $qwenTaskUserPresent
} | ConvertTo-Json -Compress
if (-not $qwenTaskInherited -and $qwenTaskUserPresent) {
    $env:SILICONFLOW_API_KEY = [Environment]::GetEnvironmentVariable('SILICONFLOW_API_KEY', 'User')
}
if (-not $env:SILICONFLOW_API_KEY) {
    throw 'SILICONFLOW_API_KEY is not configured in process or user environment.'
}
$qwenTaskPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $qwenTaskPython)) {
    throw 'Install requirements_qwen.txt in the project-local .venv first.'
}
& $qwenTaskPython -B (Join-Path $PSScriptRoot 'qwen_smoke_test.py') --question-id $QuestionId
exit $LASTEXITCODE
