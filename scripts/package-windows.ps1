[CmdletBinding()]
param([string]$OutputDirectory)

$ErrorActionPreference = 'Stop'

function Get-Sha256([string]$Path) {
    $hasher = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($Path)
    try { return [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
    finally { $stream.Dispose(); $hasher.Dispose() }
}

$root = Split-Path -Parent $PSScriptRoot
$manifest = Get-Content -Raw -LiteralPath (Join-Path $root 'package.json') -Encoding UTF8 | ConvertFrom-Json
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $root 'dist' }
$output = [IO.Path]::GetFullPath($OutputDirectory)
[IO.Directory]::CreateDirectory($output) | Out-Null

Push-Location -LiteralPath $root
try {
    $pack = npm.cmd pack --pack-destination $output --json
    if ($LASTEXITCODE -ne 0) { throw 'npm pack failed' }
    $pack | node test/check-package.mjs
    if ($LASTEXITCODE -ne 0) { throw 'Bundle did not pass the package checks' }
} finally {
    Pop-Location
}

$package = Join-Path $output "$($manifest.name)-$($manifest.version).tgz"
$files = @(
    (Join-Path $PSScriptRoot 'install-desktop.cmd')
    (Join-Path $PSScriptRoot 'install-desktop.ps1')
    $package
)
$zip = Join-Path $output "dsh-memory-$($manifest.version)-windows.zip"
Compress-Archive -LiteralPath $files -DestinationPath $zip -Force
$hashes = foreach ($file in @($zip, $package)) {
    "$(Get-Sha256 $file)  $([IO.Path]::GetFileName($file))"
}
$hashes | Set-Content -LiteralPath (Join-Path $output 'SHA256SUMS.txt') -Encoding ASCII
Get-Item -LiteralPath $zip, $package | Select-Object FullName, Length
