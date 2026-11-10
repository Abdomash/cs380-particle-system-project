# Configure and build (Release by default).
#   .\scripts\build.ps1                      # Release, default Visual Studio generator
#   .\scripts\build.ps1 -Config Debug
#   .\scripts\build.ps1 -Generator "Visual Studio 17 2022"
param(
    [string]$Config = "Release",
    [string]$Generator = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root "build"

$configure = @("-S", $root, "-B", $build)
if ($Generator -ne "") { $configure += @("-G", $Generator, "-A", "x64") }
cmake @configure
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build $build --config $Config --parallel
exit $LASTEXITCODE
