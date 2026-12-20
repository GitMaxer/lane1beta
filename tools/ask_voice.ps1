[CmdletBinding()]
param(
    [Parameter(Mandatory, Position=0)][string[]]$Prompt,
    [string]$Model,
    [string]$Python,
    [ValidateRange(1,64)][int]$MaxTokens = 32,
    [switch]$Continuous,
    [switch]$ContrastMemory,
    [ValidateRange(0,4096)][int]$RestTicks = 0,
    [switch]$CpuOnly
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$session = Join-Path $root 'reports/speech/voice_recovery'
if ($Continuous) {
    $session = Join-Path $root 'reports/speech/voice_state_alignment'
}
if ($RestTicks -and -not $Continuous) {
    throw '-RestTicks requires a continuous series.'
}
if ($ContrastMemory) {
    if ($Model) { throw 'Choose either -ContrastMemory or an explicit -Model.' }
    $session = Join-Path $root 'reports/speech/voice_memory_reliability'
    $Model = Join-Path $session 'corrected42.pt'
}
if ($Python -and $CpuOnly) {
    throw 'Choose either -CpuOnly or an explicit -Python interpreter.'
}
if ($CpuOnly) {
    $Python = Join-Path $root 'reports/speech/.venvs/voice_cpu314/Scripts/python.exe'
} elseif (-not $Python) {
    $Python = Join-Path $root 'reports/speech/.venvs/speech013r_py314/Scripts/python.exe'
}
if (-not $Model) {
    $Model = if ($Continuous) {
        Join-Path $session 'dialogue42.pt'
    } else {
        Join-Path $session 'bilingual.pt'
    }
}
$Python = (Resolve-Path -LiteralPath $Python).Path
$Model = (Resolve-Path -LiteralPath $Model).Path
$log = Join-Path $session ('ask_' + [guid]::NewGuid().ToString('N') + '.log')
$run = @('-I','-B',(Join-Path $PSScriptRoot 'mesh_voice.py'),'ask',$Model,'--max-tokens',$MaxTokens)
if ($Continuous) { $run += '--continuous' }
if ($RestTicks) { $run += ('--rest-ticks', "$RestTicks") }
foreach ($message in $Prompt) {
    $run += ('--prompt=' + $message)
}
$limits = if ($CpuOnly) {
    @('--ram-pct','8','--ram-free-pct','60','--cpu-pct','25')
} else {
    @('--ram-pct','13','--cpu-pct','30')
}
& $Python -B (Join-Path $PSScriptRoot 'limited_run.py') @limits --log $log -- $Python @run
if ($LASTEXITCODE -ne 0) { throw "Voice process failed. See $log" }
Get-Content -LiteralPath $log -Encoding utf8 | ForEach-Object {
    if ($_.StartsWith('{')) {
        $row = ConvertFrom-Json -InputObject $_
        if ($row.stage -eq 'free') {
            [PSCustomObject]@{ Prompt=$row.prompt; Answer=$row.answer; Stop=$row.finish }
        }
    }
}
Write-Verbose "Trace $log"
