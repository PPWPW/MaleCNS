# Render training curves with the Windows built-in scientific charting library.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
Add-Type -AssemblyName System.Drawing
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskData = Get-Content -LiteralPath (Join-Path $taskRoot 'runs\xl-training-analysis.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$taskChart = New-Object System.Windows.Forms.DataVisualization.Charting.Chart
$taskChart.Width = 1600
$taskChart.Height = 1320
$taskChart.BackColor = [System.Drawing.Color]::White
$taskChart.AntiAliasing = 'All'
$taskChart.TextAntiAliasingQuality = 'High'
$taskChart.Font = New-Object System.Drawing.Font('Segoe UI', 14)
$taskTitle = $taskChart.Titles.Add('MaleCNS 4096 | 60,000 value updates')
$taskTitle.Font = New-Object System.Drawing.Font('Segoe UI', 23, [System.Drawing.FontStyle]::Bold)
$taskTitle.ForeColor = [System.Drawing.Color]::FromArgb(32,44,48)
$taskFoot = $taskChart.Titles.Add('Dashed line: selected 5k checkpoint. Search: forward, 15 s / 100k expansions / batch 32 / w=5; validation only.')
$taskFoot.Docking = 'Bottom'
$taskFoot.Font = New-Object System.Drawing.Font('Segoe UI', 13)
$taskFoot.ForeColor = [System.Drawing.Color]::DimGray
$taskLegend = New-Object System.Windows.Forms.DataVisualization.Charting.Legend('Legend')
$taskLegend.Docking = 'Bottom'
$taskLegend.Font = New-Object System.Drawing.Font('Segoe UI', 13)
$taskLegend.LegendStyle = 'Table'
$taskLegend.TableStyle = 'Wide'
$taskChart.Legends.Add($taskLegend)

function Add-TaskArea([string]$TaskName, [single]$TaskY, [string]$TaskYTitle, [double]$TaskMaximum, [double]$TaskInterval) {
    $taskArea = New-Object System.Windows.Forms.DataVisualization.Charting.ChartArea($TaskName)
    $taskArea.Position = New-Object System.Windows.Forms.DataVisualization.Charting.ElementPosition(4, $TaskY, 93, 24)
    $taskArea.AxisX.Minimum = 0
    $taskArea.AxisX.Maximum = 60
    $taskArea.AxisX.Interval = 10
    $taskArea.AxisX.Title = 'Training updates (thousands)'
    $taskArea.AxisY.Minimum = 0
    $taskArea.AxisY.Maximum = $TaskMaximum
    $taskArea.AxisY.Interval = $TaskInterval
    $taskArea.AxisY.Title = $TaskYTitle
    foreach ($taskAxis in @($taskArea.AxisX, $taskArea.AxisY)) {
        $taskAxis.LabelStyle.Font = New-Object System.Drawing.Font('Segoe UI', 14)
        $taskAxis.TitleFont = New-Object System.Drawing.Font('Segoe UI', 15)
        $taskAxis.MajorGrid.LineColor = [System.Drawing.Color]::FromArgb(231,234,236)
        $taskAxis.LineColor = [System.Drawing.Color]::FromArgb(105,115,119)
        $taskAxis.MajorTickMark.LineColor = $taskAxis.LineColor
    }
    $taskStrip = New-Object System.Windows.Forms.DataVisualization.Charting.StripLine
    $taskStrip.IntervalOffset = 5
    $taskStrip.StripWidth = 0
    $taskStrip.BorderColor = [System.Drawing.Color]::FromArgb(175,134,44)
    $taskStrip.BorderDashStyle = 'Dash'
    $taskStrip.BorderWidth = 2
    $taskArea.AxisX.StripLines.Add($taskStrip)
    $taskChart.ChartAreas.Add($taskArea)
}

function Add-TaskLine([string]$TaskName, [string]$TaskAreaName, [string]$TaskColor, [bool]$TaskMarkers) {
    $taskSeries = New-Object System.Windows.Forms.DataVisualization.Charting.Series($TaskName)
    $taskSeries.ChartArea = $TaskAreaName
    $taskSeries.ChartType = 'Line'
    $taskSeries.BorderWidth = 3
    $taskSeries.Color = [System.Drawing.ColorTranslator]::FromHtml($TaskColor)
    if ($TaskMarkers) { $taskSeries.MarkerStyle = 'Circle'; $taskSeries.MarkerSize = 9 }
    $taskChart.Series.Add($taskSeries)
    return $taskSeries
}

Add-TaskArea 'mae' 7 'Exact-depth MAE' 0.7 0.1
Add-TaskArea 'loss' 33 'Training MSE' 0.26 0.05
Add-TaskArea 'search' 59 'Validation solved' 24 4
$taskMAE = Add-TaskLine 'Exact shallow validation MAE' 'mae' '#287b71' $false
[void]$taskMAE.Points.AddXY(0, $taskData.summary.best_search_validation.val_mae)
# Use the actual warm-start record rather than the selected model value.
$taskMAE.Points[0].YValues = [double[]]@($taskData.search_validation_history[0].val_mae)
$taskMSE = Add-TaskLine 'Total MSE' 'loss' '#287b71' $false
$taskBellman = Add-TaskLine 'Bellman MSE' 'loss' '#416ba1' $false
$taskAnchor = Add-TaskLine 'Anchor MSE' 'loss' '#b87936' $false
foreach ($taskRow in $taskData.training) {
    $taskX = [double]$taskRow.step / 1000
    [void]$taskMAE.Points.AddXY($taskX, [double]$taskRow.val_mae)
    [void]$taskMSE.Points.AddXY($taskX, [double]$taskRow.train_mse)
    [void]$taskBellman.Points.AddXY($taskX, [double]$taskRow.bellman_mse)
    [void]$taskAnchor.Points.AddXY($taskX, [double]$taskRow.anchor_mse)
}
$taskAll = Add-TaskLine 'All validation states (24 cases)' 'search' '#416ba1' $true
$taskShort = Add-TaskLine '10/14 generated moves (8 cases)' 'search' '#287b71' $true
$taskLong = Add-TaskLine '20/25/30/100 generated moves (16 cases)' 'search' '#b87936' $true
foreach ($taskRow in $taskData.search_validation_history) {
    $taskX = [double]$taskRow.step / 1000
    $taskShortCount = [int]$taskRow.per_generating_depth.'10'.solved + [int]$taskRow.per_generating_depth.'14'.solved
    $taskLongCount = [int]$taskRow.solved - $taskShortCount
    [void]$taskAll.Points.AddXY($taskX, [int]$taskRow.solved)
    [void]$taskShort.Points.AddXY($taskX, $taskShortCount)
    [void]$taskLong.Points.AddXY($taskX, $taskLongCount)
}
$taskOutput = Join-Path $taskRoot 'runs\xl-training-curves.png'
$taskChart.SaveImage($taskOutput, [System.Windows.Forms.DataVisualization.Charting.ChartImageFormat]::Png)
$taskChart.Dispose()
Write-Output $taskOutput
