$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot 'tools\python\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'The embedded Python runtime is missing. Build it with model-provider\build-model-pack.ps1 or use the Windows installer.'
}
& $python -B (Join-Path $PSScriptRoot 'launch.pyw')
exit $LASTEXITCODE
