# Runs the unit tests (no window) and the end-to-end self-test (hidden window).
#   .\scripts\test.ps1            # both
#   .\scripts\test.ps1 -Unit      # unit tests only
param([string]$Config = "Release", [switch]$Unit, [string]$Filter = "")
$ErrorActionPreference = "Stop"
$bin = Join-Path (Split-Path -Parent $PSScriptRoot) "build\$Config"

& "$bin\particles_tests.exe" $Filter
$unit = $LASTEXITCODE
if ($Unit) { exit $unit }
& "$bin\particles.exe" --selftest --hidden
$e2e = $LASTEXITCODE
Write-Host ("unit: " + $(if ($unit -eq 0) { "PASS" } else { "FAIL" }) + "   e2e: " + $(if ($e2e -eq 0) { "PASS" } else { "FAIL" }))
if ($unit -ne 0 -or $e2e -ne 0) { exit 1 }
