# Roll back to the `previous` model version. No reindex: catalog_v<previous> was kept.
#   .\scripts\rollback.ps1          # Kubernetes
#   .\scripts\rollback.ps1 -Local   # no cluster
param([switch]$Local)
$ErrorActionPreference = "Stop"

$v = python -m common.promote get previous
if ($LASTEXITCODE -ne 0) { exit 1 }
Write-Host "rolling back to v$v"

if ($Local) {
    Write-Host "restart the API now:  `$env:MODEL_VERSION = '$v'; uvicorn app.main:app --port 8000"
    Read-Host "press Enter once /healthz shows v$v"
} else {
    helm upgrade stylelens-api deploy/helm/stylelens-api --reuse-values `
        --set-string model.version=$v --wait --timeout 5m
    if ($LASTEXITCODE -ne 0) { Write-Host "rollout failed: aliases unchanged"; exit 1 }
}

python -m common.promote move $v
