# memagent 每日备份包装器
# 用法：powershell -NoProfile -ExecutionPolicy Bypass -File scripts\backup.ps1
# 计划任务（一次性注册）：
#   schtasks /Create /SC DAILY /ST 03:30 /TN "memagent-backup" ^
#     /TR "powershell -NoProfile -ExecutionPolicy Bypass -File ""C:\Projects\005-memory-agent\scripts\backup.ps1"""

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = $env:MEMAGENT_PYTHON
if (-not $py) { $py = "python" }
$logDir = Join-Path $root "data\backups"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "backup.log"

$stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
try {
    $out = & $py (Join-Path $root "main.py") backup --tag daily 2>&1 | Out-String
    $code = $LASTEXITCODE
    Add-Content -Path $log -Encoding utf8 -Value "[$stamp] exit=$code"
    Add-Content -Path $log -Encoding utf8 -Value $out.Trim()
    if ($code -ne 0) { exit $code }
    Write-Output $out.Trim()
} catch {
    Add-Content -Path $log -Encoding utf8 -Value "[$stamp] EXCEPTION: $_"
    throw
}
