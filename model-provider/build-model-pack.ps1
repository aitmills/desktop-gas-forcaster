[CmdletBinding()]
param([switch]$Force)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$workbenchRoot = Split-Path -Parent $PSScriptRoot
$pythonRoot = Join-Path $workbenchRoot "tools\python"
$pythonExe = Join-Path $pythonRoot "python.exe"
$pythonArchive = Join-Path ([System.IO.Path]::GetTempPath()) "udw-python-3.12.10-embed-amd64.zip"
$getPipPath = Join-Path ([System.IO.Path]::GetTempPath()) "udw-get-pip.py"
$pythonUrl = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip"
$pythonMd5 = "fe8ef205f2e9c3ba44d0cf9954e1abd3"

if ($Force -and (Test-Path -LiteralPath $pythonRoot)) {
    Remove-Item -LiteralPath $pythonRoot -Recurse -Force
}

if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    if (-not (Test-Path -LiteralPath $pythonArchive -PathType Leaf)) {
        Invoke-WebRequest -Uri $pythonUrl -OutFile $pythonArchive
    }
    $actualMd5 = (Get-FileHash -LiteralPath $pythonArchive -Algorithm MD5).Hash.ToLowerInvariant()
    if ($actualMd5 -ne $pythonMd5) { throw "Embedded Python checksum mismatch: $actualMd5" }
    [System.IO.Directory]::CreateDirectory($pythonRoot) | Out-Null
    Expand-Archive -LiteralPath $pythonArchive -DestinationPath $pythonRoot -Force
    $pthPath = Join-Path $pythonRoot "python312._pth"
    $pth = Get-Content -LiteralPath $pthPath | Where-Object { $_ -ne "#import site" }
    @($pth + "Lib\site-packages" + "import site") | Set-Content -LiteralPath $pthPath -Encoding ASCII
}

if (-not (Test-Path -LiteralPath (Join-Path $pythonRoot "Scripts\pip.exe") -PathType Leaf)) {
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPipPath
    & $pythonExe $getPipPath --disable-pip-version-check --no-warn-script-location
    if ($LASTEXITCODE -ne 0) { throw "pip bootstrap failed with exit code $LASTEXITCODE." }
}

$requirementsPath = Join-Path $PSScriptRoot "requirements-model-pack.lock.txt"
if (-not (Test-Path -LiteralPath $requirementsPath -PathType Leaf)) { $requirementsPath = Join-Path $PSScriptRoot "requirements-model-pack.txt" }
& $pythonExe -m pip install --disable-pip-version-check --no-warn-script-location --only-binary=:all: -r $requirementsPath
if ($LASTEXITCODE -ne 0) { throw "Model package installation failed with exit code $LASTEXITCODE." }

$freezeJson = & $pythonExe -m pip list --format=json --disable-pip-version-check
if ($LASTEXITCODE -ne 0) { throw "Could not inventory the packaged Python environment." }
[System.IO.File]::WriteAllText((Join-Path $PSScriptRoot "packages.lock.json"), $freezeJson, [System.Text.UTF8Encoding]::new($false))

$status = & $pythonExe (Join-Path $PSScriptRoot "model_runner.py") --status
if ($LASTEXITCODE -ne 0) { throw "Packaged provider self-check failed: $status" }
Write-Host $status
