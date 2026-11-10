# Runs the benchmarks and writes results\<timestamp>_<gpu>\ (see README).
#   .\scripts\bench.ps1                               # everything (~10-20 min)
#   .\scripts\bench.ps1 -Quick                        # fewer sizes and reps (~2 min)
#   .\scripts\bench.ps1 -Experiments sort,radix_bits  # a subset
param([string]$Config = "Release", [switch]$Quick, [string]$Experiments = "", [string]$Out = "")
$ErrorActionPreference = "Stop"
$bin = Join-Path (Split-Path -Parent $PSScriptRoot) "build\$Config"
$benchArgs = @()
if ($Quick) { $benchArgs += "--quick" }
if ($Experiments -ne "") { $benchArgs += @("--experiments", $Experiments) }
if ($Out -ne "") { $benchArgs += @("--out", $Out) }
& "$bin\particles_bench.exe" @benchArgs
exit $LASTEXITCODE
