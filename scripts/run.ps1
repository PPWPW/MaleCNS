# Run from any directory. Uses existing packages; does not alter the shared conda env.
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)
$ErrorActionPreference = "Stop"
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskPython = $env:MALECNS_PYTHON
if (-not $taskPython) {
    $taskVenv = Join-Path $taskRoot ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $taskVenv) {
        $taskPython = $taskVenv
    } elseif (Test-Path -LiteralPath "D:\Lerobot\.conda\lerobot\python.exe") {
        $taskPython = "D:\Lerobot\.conda\lerobot\python.exe"
    } elseif (Test-Path -LiteralPath "D:\conda\envs\lerobot\python.exe") {
        $taskPython = "D:\conda\envs\lerobot\python.exe"
    } else {
        $taskPython = "python"
    }
}
$taskOriginalPythonPath = $env:PYTHONPATH
$taskSource = Join-Path $taskRoot "src"
$env:PYTHONPATH = if ($taskOriginalPythonPath) { "$taskSource;$taskOriginalPythonPath" } else { $taskSource }
Push-Location -LiteralPath $taskRoot
try {
    if (-not $CliArgs) { $CliArgs = @("doctor") }
    & $taskPython -X utf8 -m malecns_cube @CliArgs
    $taskExitCode = $LASTEXITCODE
} finally {
    Pop-Location
    $env:PYTHONPATH = $taskOriginalPythonPath
}
exit $taskExitCode
