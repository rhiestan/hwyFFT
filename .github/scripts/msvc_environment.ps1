# Sets the environment of a vcvars batch file for all later steps of a job.
#
#   msvc_environment.ps1 "<batch file> [arguments]" [<directory of LLVM's bin>]
#
# With the second argument (x64 or ARM64), the clang-cl that comes with Visual
# Studio is the first on the PATH: MSVC's standard library rejects a Clang
# older than it expects (STL1000), and the runner's own LLVM can lag behind.
param([string] $Vcvars, [string] $Llvm = "")
$ErrorActionPreference = "Stop"

$installer = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer"
# The batch files look for vswhere.exe on the PATH.
$env:Path += ";$installer"
$vs = & "$installer\vswhere.exe" -latest -products * -property installationPath
$name, $arguments = $Vcvars -split " ", 2
$batch = "$vs\VC\Auxiliary\Build\$name"
if (-not (Test-Path $batch)) { throw "$batch does not exist" }
$variables = cmd /c "`"$batch`" $arguments >nul && set"
if ($LASTEXITCODE -ne 0) { throw "$Vcvars failed" }
$variables | Select-String '^[^=]+=' | ForEach-Object { $_.Line } |
  Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append

if ($Llvm -ne "") {
  $bin = "$vs\VC\Tools\Llvm\$Llvm\bin"
  & "$bin\clang-cl.exe" --version
  if ($LASTEXITCODE -ne 0) { throw "no clang-cl in $bin" }
  $bin | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
}
