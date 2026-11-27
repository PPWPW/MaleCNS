# Start the interactive project from any working directory.
param(
    [string]$Checkpoint,
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",
    [int]$Port = 8765,
    [ValidateSet("classic", "embodied")]
    [string]$View = "classic",
    [switch]$Embodied,
    [switch]$NoOpen
)
$selectedView = if ($Embodied) { "embodied" } else { $View }
$taskAppArgs = @("app", "--device", $Device, "--port", "$Port", "--view", $selectedView)
if ($Checkpoint) { $taskAppArgs += @("--checkpoint", $Checkpoint) }
if ($NoOpen) { $taskAppArgs += "--no-open" }
& (Join-Path $PSScriptRoot "run.ps1") @taskAppArgs
exit $LASTEXITCODE
