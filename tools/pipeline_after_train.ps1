$ErrorActionPreference = 'Continue'
$root = 'C:\Users\yarma\Desktop\Ziwago18'
$produce = 'D:\Ziwago18-storage\Produce'
$log = "$produce\pipeline_after_train_20261116.log"

function Write-Log([string]$text) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $text
    Add-Content -Path $log -Value $line -Encoding UTF8
}

Write-Log "waiting for the training process to exit"
while ($true) {
    $trainer = Get-Process python -ErrorAction SilentlyContinue |
        Where-Object { $_.StartTime -gt (Get-Date).AddHours(-3) -and
                       $_.PrivateMemorySize64 -gt 2GB }
    if (-not $trainer) { break }
    Start-Sleep -Seconds 20
}
Write-Log "training finished"

$ckpt = Get-ChildItem "$produce\checkpoints" -Filter 'ziwago_v20_*.pt' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $ckpt) { Write-Log "no v20 checkpoint found"; exit 1 }
Write-Log ("probing checkpoint {0} ({1:N2} GB)" -f $ckpt.Name, ($ckpt.Length / 1GB))

$probe = "$produce\probe_beyonce_2.jsonl"
$cmd = "cd /d $root && python tools\limited_run.py --ram-free-pct 85 --cpu-pct 85 " +
       "--log $produce\genprobe_beyonce_20261116.log -- python tools\check_v20_generation.py " +
       "--versions 20 --checkpoint `"$($ckpt.FullName)`" --curriculum `"$probe`" --questions 2 " +
       ">> $produce\genprobe_beyonce_20261116.out 2>&1"
Start-Process cmd.exe -ArgumentList '/c', $cmd -WindowStyle Hidden | Out-Null
Write-Log "probe launched"

$deadline = (Get-Date).AddMinutes(40)
while ((Get-Date) -lt $deadline) {
    $out = "$produce\genprobe_beyonce_20261116.out"
    if (Test-Path $out) {
        $summary = Select-String -Path $out -Pattern '"stage": "summary"' -ErrorAction SilentlyContinue
        if ($summary) {
            Add-Content -Path $log -Value $summary.Line -Encoding UTF8
            Write-Log "probe summary captured"
            break
        }
    }
    Start-Sleep -Seconds 20
}
Write-Log "done"
