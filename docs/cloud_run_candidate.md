# TeamFlow Cloud Run candidate rollout

Run these PowerShell commands from the TeamFlow repository after reviewing and committing the integration. The service runs in `asia-south1` and uses the `global` Vertex AI endpoint. The Cloud Run runtime identity is `teamflow-runtime@neuro-forge-teamflow.iam.gserviceaccount.com`. The existing Dockerfile starts Streamlit on `0.0.0.0:$PORT`, with `8080` as its local default.

## Record production traffic and prepare the reviewed source

```powershell
$project = 'neuro-forge-teamflow'
$region = 'asia-south1'
$service = 'teamflow'
$runtime = 'teamflow-runtime@neuro-forge-teamflow.iam.gserviceaccount.com'
$tag = 'integration-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$release = git rev-parse --verify 'HEAD^{commit}'
if ($LASTEXITCODE -ne 0) { throw 'Could not resolve the reviewed commit.' }
$rollout = Join-Path ([System.IO.Path]::GetTempPath()) "teamflow-$tag"
New-Item -ItemType Directory -Path $rollout -ErrorAction Stop | Out-Null
$source = Join-Path $rollout 'source'
$zip = Join-Path $rollout 'source.zip'
$rollbackFile = Join-Path $rollout 'rollback-targets.txt'

function Get-TeamFlowService {
    $json = gcloud run services describe $service --project $project --region $region --format=json
    if ($LASTEXITCODE -ne 0) { throw 'Could not read Cloud Run service state.' }
    $json | ConvertFrom-Json
}

function Get-ProductionTargets($state) {
    $targets = @($state.status.traffic | Where-Object { $_.percent -gt 0 })
    if (($targets | Measure-Object -Property percent -Sum).Sum -ne 100 -or
        @($targets | Where-Object { -not $_.revisionName }).Count) {
        throw 'Could not resolve 100% of current traffic to concrete revisions.'
    }
    ($targets | Group-Object revisionName | Sort-Object Name | ForEach-Object {
        '{0}={1}' -f $_.Name, ($_.Group | Measure-Object -Property percent -Sum).Sum
    }) -join ','
}

$before = Get-TeamFlowService
if ($before.spec.template.spec.serviceAccountName -ne $runtime) { throw 'Unexpected runtime service account.' }
if ($before.status.traffic.tag -contains $tag) { throw 'Candidate tag already exists.' }
Get-ProductionTargets $before | Set-Content -LiteralPath $rollbackFile -Encoding ascii
Write-Host "Keep this rollback file: $rollbackFile"

git archive --format=zip --output=$zip $release
if ($LASTEXITCODE -ne 0) { throw 'Could not package the reviewed source.' }
Expand-Archive -LiteralPath $zip -DestinationPath $source -ErrorAction Stop
if (Test-Path -LiteralPath (Join-Path $source '.env')) { throw 'The source archive contains .env.' }
if (Test-Path -LiteralPath (Join-Path $source 'env')) { throw 'The source archive contains env.' }
```

## Deploy a tagged candidate with 0% production traffic

To enable Mistral on the candidate, first provision a Secret Manager secret named `teamflow-mistral-api-key` with a rotated key. Grant the existing runtime identity `roles/secretmanager.secretAccessor` on that secret. Use a numeric secret version for a reproducible revision. The Mistral binding is optional and Gemini continues to use Vertex AI Application Default Credentials. [Cloud Run secret configuration](https://docs.cloud.google.com/run/docs/configuring/services/secrets)

```powershell
$secretFlags = @()
# To enable Mistral, set this to the actual numeric version of the provisioned secret.
# $mistralVersion = '1'
# $secretFlags = @("--update-secrets=MISTRAL_API_KEY=teamflow-mistral-api-key:$mistralVersion")

gcloud run deploy $service --project $project --region $region --source $source --no-traffic --tag $tag --quiet @secretFlags
if ($LASTEXITCODE -ne 0) { throw 'Candidate deployment failed.' }
$after = Get-TeamFlowService
$candidate = @($after.status.traffic | Where-Object tag -eq $tag)
if ($candidate.Count -ne 1 -or -not $candidate[0].revisionName -or [int]$candidate[0].percent -ne 0) {
    throw 'Could not verify a single tagged candidate with zero production traffic.'
}
if ((Get-ProductionTargets $after) -ne (Get-Content -Raw -LiteralPath $rollbackFile).Trim()) {
    throw 'Production traffic differs from the saved allocation.'
}
$candidateRevision = $candidate[0].revisionName
gcloud run services proxy $service --project $project --region $region --tag $tag --port 8080
```

While the authenticated proxy runs, check `Invoke-WebRequest http://localhost:8080/_stcore/health` from a second PowerShell window. Open `http://localhost:8080` and run C11 in Offline All Four, a custom case in Auto, and one Gemini case. If Mistral is enabled, run C11 in Single with Mistral. Check that the model returned a structured result and the JSON and CSV downloads work. Then stop the proxy with Ctrl+C. [Cloud Run proxy reference](https://docs.cloud.google.com/sdk/gcloud/reference/run/services/proxy)

## Promote or roll back

After the candidate passes, promote its concrete revision from the same PowerShell session.

```powershell
$current = Get-TeamFlowService
if ((Get-ProductionTargets $current) -ne (Get-Content -Raw -LiteralPath $rollbackFile).Trim() -or
    -not ($current.status.traffic | Where-Object { $_.tag -eq $tag -and $_.revisionName -eq $candidateRevision })) {
    throw 'Production traffic or the candidate tag changed after verification.'
}
gcloud run services update-traffic $service --project $project --region $region "--to-revisions=$candidateRevision=100"
if ($LASTEXITCODE -ne 0 -or (Get-ProductionTargets (Get-TeamFlowService)) -ne "$candidateRevision=100") {
    throw 'Could not verify candidate promotion.'
}
```

If a promoted candidate fails, restore the saved production allocation. Use the path printed during the preflight if you have opened a new shell.

```powershell
$rollbackTargets = (Get-Content -Raw -LiteralPath $rollbackFile -ErrorAction Stop).Trim()
gcloud run services update-traffic teamflow --project neuro-forge-teamflow --region asia-south1 "--to-revisions=$rollbackTargets"
if ($LASTEXITCODE -ne 0) { throw 'Could not restore the saved production targets.' }
gcloud run services describe teamflow --project neuro-forge-teamflow --region asia-south1 --format='table(status.traffic.revisionName,status.traffic.percent,status.traffic.tag)'
```

A candidate that failed at 0% can be untagged with `gcloud run services update-traffic teamflow --project neuro-forge-teamflow --region asia-south1 "--remove-tags=$tag"`. [Cloud Run rollout and rollback reference](https://docs.cloud.google.com/run/docs/rollouts-rollbacks-traffic-migration)
