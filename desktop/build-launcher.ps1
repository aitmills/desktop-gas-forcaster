[CmdletBinding()]
param(
    [string]$OutputDirectory = (Split-Path -Parent $PSScriptRoot)
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$sourcePath = Join-Path $PSScriptRoot "Launcher.cs"
$outputPath = Join-Path $OutputDirectory "UnifiedDemandWorkbench.exe"
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null

$compiler = Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path -LiteralPath $compiler -PathType Leaf)) {
    throw "The built-in 64-bit Windows C# compiler was not found at $compiler."
}
& $compiler /nologo /target:winexe /platform:x64 /optimize+ "/out:$outputPath" /reference:System.Windows.Forms.dll $sourcePath
if ($LASTEXITCODE -ne 0) { throw "Launcher compilation failed with exit code $LASTEXITCODE." }
Write-Host "Built $outputPath"
