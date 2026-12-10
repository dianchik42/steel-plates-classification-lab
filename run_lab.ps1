param(
    [switch]$Quick,
    [string]$Output = "results/full"
)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    # Сначала: py -3.12 -m venv .venv
    # Затем:   .\.venv\Scripts\python.exe -m pip install -e .
    $taskPython = Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
    if (-not (Test-Path -LiteralPath $taskPython)) {
        throw "Create .venv and install this project first. See comments in run_lab.ps1."
    }
    $taskArguments = @("-m", "steel_lab", "--output", $Output)
    if ($Quick) { $taskArguments += "--quick" }
    & $taskPython @taskArguments
    if ($LASTEXITCODE -ne 0) { throw "Laboratory run failed: exit code $LASTEXITCODE" }
}
finally { Pop-Location }
