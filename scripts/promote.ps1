# Promote the MLflow `candidate`: gate -> roll out the API on version N -> move aliases.
#   .\scripts\promote.ps1          # Kubernetes (helm release stylelens-api)
#   .\scripts\promote.ps1 -Local   # no cluster: restart uvicorn yourself with MODEL_VERSION=N
param([switch]$Local)
$ErrorActionPreference = "Stop"

$v = python -m common.promote get candidate
if ($LASTEXITCODE -ne 0) { exit 1 }
Write-Host "candidate: v$v"

python -m eval.gate --candidate $v  # same version as read above, not re-resolved
if ($LASTEXITCODE -ne 0) { Write-Host "gate failed: v$v not promoted"; exit 1 }

if ($Local) {
    Write-Host "restart the API now:  `$env:MODEL_VERSION = '$v'; uvicorn app.main:app --port 8000"
    Read-Host "press Enter once /healthz shows v$v"
} else {
    # The rollout is a `helm upgrade` of an existing release; installing it is README step 4.
    if (-not (helm list -q --filter '^stylelens-api$')) { Write-Host "helm release stylelens-api not found: install the API first"; exit 1 }
    # --wait: if the new pods never become ready (e.g. catalog_v$v missing), the old ones keep serving
    helm upgrade stylelens-api deploy/helm/stylelens-api --reuse-values `
        --set-string model.version=$v --wait --timeout 5m
    if ($LASTEXITCODE -ne 0) { Write-Host "rollout failed: aliases unchanged"; exit 1 }
}

python -m common.promote move $v
