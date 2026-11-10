# Starts the interactive viewer. Extra arguments are passed through, e.g.
#   .\scripts\run.ps1 --scene smoke --n 2000000
param([string]$Config = "Release")
$bin = Join-Path (Split-Path -Parent $PSScriptRoot) "build\$Config"
& "$bin\particles.exe" @args
