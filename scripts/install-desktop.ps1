[CmdletBinding()]
param(
    [string]$DshCli,
    [string]$Bundle
)

$ErrorActionPreference = 'Stop'

function Get-Sha256([string]$Path) {
    $hasher = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($Path)
    try { return [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
    finally { $stream.Dispose(); $hasher.Dispose() }
}

$packageName = 'dsh-supermemory-plugin'

function Find-DesktopCli {
    if ($DshCli) {
        return (Get-Item -LiteralPath $DshCli).FullName
    }
    $roots = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\DeepSeek Harness')
        (Join-Path $env:ProgramFiles 'DeepSeek Harness')
    )
    $roots += @(Get-Process -Name 'DeepSeek Harness' -ErrorAction SilentlyContinue |
        Where-Object Path | ForEach-Object { Split-Path -Parent $_.Path })
    foreach ($registry in @(
        'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall'
        'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall'
        'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall'
    )) {
        if (-not (Test-Path -LiteralPath $registry)) { continue }
        foreach ($key in Get-ChildItem -LiteralPath $registry) {
            $app = Get-ItemProperty -LiteralPath $key.PSPath
            if ($app.DisplayName -notlike 'DeepSeek Harness*') { continue }
            if ($app.InstallLocation) { $roots += $app.InstallLocation.Trim('"') }
            if ($app.DisplayIcon -match '^"?([^"]*?\.exe)"?(?:,\d+)?$') {
                $roots += Split-Path -Parent $Matches[1]
            }
        }
    }
    foreach ($root in ($roots | Select-Object -Unique)) {
        $candidate = Join-Path $root 'resources\runtime\cli\bin\dsh.cmd'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    throw 'Desktop CLI was not found. Pass -DshCli with the installed resources\runtime\cli\bin\dsh.cmd.'
}

$defaultHome = Join-Path $env:USERPROFILE '.dsh'
$dshHome = if ($env:DSH_HOME) { [IO.Path]::GetFullPath($env:DSH_HOME) } else { $defaultHome }
$profile = Join-Path $dshHome 'profiles\desktop'
$manifestPath = Join-Path $profile 'package.json'
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw 'Open DSH Desktop once to initialize its profile, then exit it before installing.'
}
$cli = Find-DesktopCli
if ($dshHome -eq $defaultHome -and (Get-Process -Name 'DeepSeek Harness' -ErrorAction SilentlyContinue)) {
    throw 'Fully exit DeepSeek Harness Desktop (including the tray) before installing.'
}

$python = Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $python -or $python.Source -match '\\WindowsApps\\python\.exe$') {
    throw 'Python 3.10 or newer must be available as python on PATH.'
}
& $python.Source -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'
if ($LASTEXITCODE -ne 0) { throw 'Python 3.10 or newer is required.' }

if ($Bundle) {
    $archive = Get-Item -LiteralPath $Bundle
} else {
    $archives = @(Get-ChildItem -LiteralPath $PSScriptRoot -File -Filter "$packageName-*.tgz")
    if ($archives.Count -ne 1) { throw 'Extract the release ZIP so the installer and exactly one plugin .tgz are together.' }
    $archive = $archives[0]
}
if ($archive.Name -notmatch '^dsh-supermemory-plugin-(\d+\.\d+\.\d+(?:-[a-zA-Z0-9.-]+)?)\.tgz$') {
    throw 'The selected archive is not a dsh-supermemory-plugin release package.'
}
$version = $Matches[1]

$assets = Join-Path $profile 'local-plugins\dsh-supermemory-plugin'
[IO.Directory]::CreateDirectory($assets) | Out-Null
$installedArchive = Join-Path $assets $archive.Name
if (-not (Test-Path -LiteralPath $installedArchive)) {
    [IO.File]::Copy($archive.FullName, $installedArchive)
} elseif ((Get-Sha256 $installedArchive) -ne (Get-Sha256 $archive.FullName)) {
    throw 'A different archive with this version already exists. Use a different release version.'
}
$manifest = Get-Content -Raw -LiteralPath $manifestPath -Encoding UTF8 | ConvertFrom-Json
if (@($manifest.dsh.profile.bundles) -contains 'dsh-memory-agent') {
    throw 'Disable the legacy dsh-memory-agent bundle in DSH before installing this bundle.'
}

$spec = 'file:' + $installedArchive.Replace('\', '/')
$module = Join-Path $profile "node_modules\$packageName"
$oldModule = Get-Item -LiteralPath $module -Force -ErrorAction SilentlyContinue
$isLegacyLink = $oldModule -and $oldModule.LinkType -in @('Junction', 'SymbolicLink') -and (
    $manifest.dependencies.$packageName -like 'link:*' -or
    ([IO.Path]::IsPathRooted([string]$oldModule.Target) -and
        -not ([IO.Path]::GetFullPath([string]$oldModule.Target)).StartsWith(
            ((Join-Path $profile 'node_modules') + '\'), [StringComparison]::OrdinalIgnoreCase))
)

function Invoke-PluginCommand([string]$Action, [string]$Argument) {
    & $cli plugin --profile desktop $Action $Argument
    if ($LASTEXITCODE -ne 0) { throw "DSH plugin manager ($Action) returned exit code $LASTEXITCODE." }
}

function Assert-Installed {
    $current = Get-Content -Raw -LiteralPath $manifestPath -Encoding UTF8 | ConvertFrom-Json
    $bundles = @($current.dsh.profile.bundles)
    $installedManifest = Join-Path $module 'package.json'
    if (-not $current.dependencies.$packageName -or
            (@($bundles | Where-Object { $_ -eq $packageName })).Count -ne 1 -or
            -not (Test-Path -LiteralPath $installedManifest -PathType Leaf)) {
        throw 'DSH did not register one active memory bundle. Check DSH plugin-manager diagnostics.'
    }
    $installed = Get-Content -Raw -LiteralPath $installedManifest -Encoding UTF8 | ConvertFrom-Json
    if ($installed.version -ne $version) { throw "Installed version differs from release $version." }
}

if ($isLegacyLink) {
    # On Windows pnpm can keep an old link in the lockfile or fail to replace
    # a junction with a package. Move just this plugin's link before the
    # official remove/add sequence so its source and settings stay recoverable.
    $backup = Join-Path $assets ('before-' + [guid]::NewGuid().ToString('N'))
    [IO.Directory]::CreateDirectory($backup) | Out-Null
    $profileFiles = @('package.json', 'pnpm-lock.yaml', 'cordis.patch.yml', 'node_modules/.modules.yaml')
    $originalLink = Join-Path $backup 'original-link'
    foreach ($file in $profileFiles) {
        $original = Join-Path $profile $file
        if (Test-Path -LiteralPath $original -PathType Leaf) {
            $snapshot = Join-Path $backup $file
            [IO.Directory]::CreateDirectory((Split-Path -Parent $snapshot)) | Out-Null
            [IO.File]::Copy($original, $snapshot)
        }
    }
    [IO.Directory]::Move($module, $originalLink)
    try {
        Invoke-PluginCommand 'remove' $packageName
        Invoke-PluginCommand 'add' $spec
        Assert-Installed
        $settingsBackup = Join-Path $backup 'cordis.patch.yml'
        if (Test-Path -LiteralPath $settingsBackup) {
            [IO.File]::Copy($settingsBackup, (Join-Path $profile 'cordis.patch.yml'), $true)
        }
    } catch {
        if (Get-Item -LiteralPath $module -Force -ErrorAction SilentlyContinue) {
            [IO.Directory]::Move($module, (Join-Path $backup 'failed-module'))
        }
        [IO.Directory]::Move($originalLink, $module)
        foreach ($file in $profileFiles) {
            $snapshot = Join-Path $backup $file
            $original = Join-Path $profile $file
            if (Test-Path -LiteralPath $snapshot) {
                [IO.File]::Copy($snapshot, $original, $true)
            } elseif (Test-Path -LiteralPath $original -PathType Leaf) {
                [IO.File]::Move($original, (Join-Path $backup ('new-' + (Split-Path -Leaf $file))))
            }
        }
        throw
    }
    Write-Host "Previous development link and profile backup: $backup"
} else {
    Invoke-PluginCommand 'add' $spec
    Assert-Installed
}
Write-Host "Installed DSH Memory $version. Open Desktop to use it."
