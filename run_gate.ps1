# Full gate run. Resumable: run it again after any interruption.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python -B -W ignore -m swappoint.run --stage gate; if ($LASTEXITCODE) { exit 1 }
python -B -W ignore -m swappoint.run --stage null; if ($LASTEXITCODE) { exit 1 }
python -B -W ignore -m swappoint.report_gate
