# Start the interactive project from any working directory.
param(
    [string]$Checkpoint,
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",
    [int]$Port = 8765,
    [switch]$NoOpen
)
$taskAppArgs = @("app", "--device", $Device, "--port", "$Port")
if ($Checkpoint) { $taskAppArgs += @("--checkpoint", $Checkpoint) }
if ($NoOpen) { $taskAppArgs += "--no-open" }
& (Join-Path $PSScriptRoot "run.ps1") @taskAppArgs
exit $LASTEXITCODE
