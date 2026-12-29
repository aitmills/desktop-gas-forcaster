[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$workbenchRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $workbenchRoot "tools\python\python.exe"
if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    & (Join-Path $workbenchRoot "model-provider\build-model-pack.ps1")
}
$nativeSite = Join-Path $workbenchRoot 'tools\native-site'
$qtWidgets = Join-Path $nativeSite 'PyQt6\QtWidgets.pyd'
if (-not (Test-Path -LiteralPath $qtWidgets -PathType Leaf)) {
    $requirements = Join-Path $workbenchRoot 'native_workbench\requirements.lock.txt'
    & $pythonExe -m pip install --disable-pip-version-check --no-deps --only-binary=:all: --target $nativeSite -r $requirements
    if ($LASTEXITCODE -ne 0) { throw "Native dependency installation failed with exit code $LASTEXITCODE." }
}
$weatherSite = Join-Path $workbenchRoot 'tools\weather-site'
if (-not (Test-Path -LiteralPath (Join-Path $weatherSite 'hmmlearn\__init__.py') -PathType Leaf)) {
    $requirements = Join-Path $workbenchRoot 'native_workbench\requirements-weather.lock.txt'
    & $pythonExe -m pip install --disable-pip-version-check --no-deps --only-binary=:all: --target $weatherSite -r $requirements
    if ($LASTEXITCODE -ne 0) { throw "Weather and state model dependency installation failed with exit code $LASTEXITCODE." }
}
& (Join-Path $workbenchRoot "desktop\build-launcher.ps1")

$compilerCandidates = @(@(
    (Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "$env:USERPROFILE\AppData\Local\Programs\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
) | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -Unique)

if (-not $compilerCandidates) {
    throw "Inno Setup 6 is required only to compile the final Setup.exe. The desktop launcher has been built successfully."
}

$scriptPath = Join-Path $PSScriptRoot "UnifiedDemandWorkbench.iss"
& $compilerCandidates[0] "/Qp" $scriptPath
if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed with exit code $LASTEXITCODE." }
