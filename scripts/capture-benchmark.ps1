param(
  [Parameter(Mandatory = $true)]
  [string]$Name,
  [int]$Port = 5173
)

$ErrorActionPreference = "Stop"
$scriptPath = Join-Path $PSScriptRoot "capture-benchmark.mjs"
node $scriptPath $Name $Port
if ($LASTEXITCODE -ne 0) {
  exit $LASTEXITCODE
}
