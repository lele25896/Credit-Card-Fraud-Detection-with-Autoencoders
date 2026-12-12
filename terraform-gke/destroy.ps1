# Tears down the GKE test. Exits 1 and lists what is left if anything that costs money survives.
# Order matters: GKE creates the load balancer, Terraform does not know it, so the Service goes first.
param([string]$Project = 'fraud-detector-499714', [string]$Region = 'europe-west1', [string]$Cluster = 'fraud')
$ErrorActionPreference = 'Stop'
$ctx = "gke_${Project}_${Region}_$Cluster"

function Get-Cloud([string[]]$list) {
    $found = & gcloud @list --project $Project --format='value(name)'
    # A failed listing must never read as "nothing left".
    if ($LASTEXITCODE -ne 0) { throw "gcloud $list failed" }
    @($found | Where-Object { $_ })
}

if (Get-Cloud @('container', 'clusters', 'list', "--filter=name=$Cluster")) {
    kubectl --context $ctx delete svc --all -n default --timeout=5m
    if ($LASTEXITCODE -ne 0) { throw 'Service not deleted: the cluster is STILL RUNNING and billed. Fix and rerun.' }
    $wait = [Diagnostics.Stopwatch]::StartNew()
    while ($rules = Get-Cloud @('compute', 'forwarding-rules', 'list')) {
        if ($wait.Elapsed.TotalMinutes -gt 5) { throw "Load balancer still there ($rules): the cluster is STILL RUNNING and billed." }
        Start-Sleep -Seconds 10
    }
}

terraform "-chdir=$PSScriptRoot" destroy -auto-approve
if ($LASTEXITCODE -ne 0) { throw 'terraform destroy failed: check the cluster in the console.' }

$left = [ordered]@{
    clusters           = Get-Cloud @('container', 'clusters', 'list')
    'forwarding rules' = Get-Cloud @('compute', 'forwarding-rules', 'list')
    addresses          = Get-Cloud @('compute', 'addresses', 'list')
    'target pools'     = Get-Cloud @('compute', 'target-pools', 'list')
    'backend services' = Get-Cloud @('compute', 'backend-services', 'list')
    instances          = Get-Cloud @('compute', 'instances', 'list')
    disks              = Get-Cloud @('compute', 'disks', 'list')
    'firewall rules'   = Get-Cloud @('compute', 'firewall-rules', 'list', '--filter=name~^(gke|k8s)')
}
$bad = $left.GetEnumerator() | Where-Object { $_.Value.Count -gt 0 }
if ($bad) {
    $bad | ForEach-Object { "LEFT BEHIND - $($_.Key): $($_.Value -join ', ')" }
    exit 1
}
'Nothing left.'
