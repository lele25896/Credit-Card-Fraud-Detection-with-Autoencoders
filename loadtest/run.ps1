# Load test on the kind cluster "fraud" (or GKE with -GkeTag), k6 as a Job on the loadgen node. Default: HPA off, 1 replica.
# -Hpa: autoscaling on, starting from 1 Pod: .\loadtest\run.ps1 -Hpa -Rates "100" -PlateauSec 60 -ScaleRate 400
# Needs the image already loaded: kind load docker-image fraud-detector:local --name fraud
# GKE: -GkeTag <image sha> runs the same test on the cluster from terraform-gke/. No host CPU there.
# Example: .\loadtest\run.ps1 -Rates "10,25,50" -PlateauSec 120 -FlatRate 25 -FlatSec 300
param(
    [string]$Rates = '10,25,50',
    [int]$PlateauSec = 120,
    [int]$FlatRate = 0,
    [int]$FlatSec = 300,
    [int]$WarmupRate = 5,
    [switch]$Hpa,
    [int]$ScaleRate = 0,
    [int]$ScaleUpSec = 90,
    [string]$GkeTag = ''
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$ctx = 'kind-fraud'
$chartArgs = @('-f', "$root\helm\fraud-detector\values-kind.yaml")
# k6 must not share a node with the API: on kind it is pinned to its own worker.
$k6Placement = 'nodeSelector: {role: loadgen}'
$k6Resources = '{}'
if ($GkeTag) {
    $ctx = 'gke_fraud-detector-499714_europe-west1_fraud'
    $chartArgs = @('-f', "$root\helm\fraud-detector\values-gke.yaml", '--set', "image.tag=$GkeTag")
    # Autopilot has no fixed nodes: keep k6 off the API's node and reserve enough CPU for it.
    $k6Placement = 'affinity: {podAntiAffinity: {requiredDuringSchedulingIgnoredDuringExecution: [{topologyKey: kubernetes.io/hostname, labelSelector: {matchLabels: {app.kubernetes.io/instance: fraud}}}]}}'
    $k6Resources = '{requests: {cpu: "2", memory: 2Gi}}'
}
$out = Join-Path $PSScriptRoot ('results\' + (Get-Date -Format 'yyyyMMdd-HHmmss'))

function Assert-Ok($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed" } }
function Invoke-Chart([string[]]$extra) {
    helm --kube-context $ctx upgrade --install fraud "$root\helm\fraud-detector" @chartArgs --wait --timeout 10m @extra | Out-Null
    Assert-Ok 'helm install of the API'
}
function Get-HostCpu {
    if ($GkeTag) { return 0 }
    # Hypervisor counter: the ordinary Windows CPU counter does not include the WSL2 VM. Class name is locale-independent.
    (Get-CimInstance Win32_PerfFormattedData_HvStats_HyperVHypervisorLogicalProcessor -Filter "Name='_Total'").PercentTotalRunTime
}

# --kubelet-insecure-tls: kind kubelets use self-signed certificates. Local test cluster only.
if (-not $GkeTag) {
    helm --kube-context $ctx upgrade --install metrics-server metrics-server --repo https://kubernetes-sigs.github.io/metrics-server/ --version 3.14.0 -n kube-system --set 'args={--kubelet-insecure-tls}' --wait --timeout 4m | Out-Null
    Assert-Ok 'metrics-server install'
}

New-Item -ItemType Directory -Force $out | Out-Null
try {
    Invoke-Chart @('--set', 'hpa.enabled=false')
    # Fresh Pod, so the memory peak belongs to this run.
    kubectl --context $ctx rollout restart deployment/fraud | Out-Null
    kubectl --context $ctx rollout status deployment/fraud --timeout=4m | Out-Null
    Assert-Ok 'rollout'
    if ($Hpa) {
        Invoke-Chart @()
        # Without a first CPU reading the HPA cannot react.
        $wait = [Diagnostics.Stopwatch]::StartNew()
        while (-not (kubectl --context $ctx get hpa fraud -o jsonpath='{.status.currentMetrics[0].resource.current.averageUtilization}')) {
            if ($wait.Elapsed.TotalSeconds -gt 180) { throw 'HPA never got a CPU reading' }
            Start-Sleep -Seconds 5
        }
        # Startup CPU can trigger a scale-up before any load; the test must begin from 1 Pod.
        # Scaling back down takes over 5 minutes (HPA stabilization window).
        $wait.Restart()
        $calm = 0
        while ($calm -lt 6) {
            if ($wait.Elapsed.TotalSeconds -gt 900) { throw 'HPA never settled at 1 Pod' }
            $n = kubectl --context $ctx get hpa fraud -o jsonpath='{.status.currentReplicas}/{.status.desiredReplicas}'
            $calm = if ($n -eq '1/1') { $calm + 1 } else { 0 }
            Start-Sleep -Seconds 5
        }
    }

    kubectl --context $ctx delete job k6 --ignore-not-found --wait | Out-Null
    kubectl --context $ctx create configmap k6-script --from-file="$PSScriptRoot\staircase.js" --dry-run=client -o yaml | kubectl --context $ctx apply -f - | Out-Null
    Assert-Ok 'configmap'
    @"
apiVersion: batch/v1
kind: Job
metadata:
  name: k6
spec:
  backoffLimit: 0
  template:
    metadata:
      annotations:
        # Autopilot removes underused nodes and once killed k6 mid-run.
        cluster-autoscaler.kubernetes.io/safe-to-evict: "false"
    spec:
      restartPolicy: Never
      $k6Placement
      containers:
        - name: k6
          image: grafana/k6:2.4.0
          args: ["run", "--quiet", "/scripts/staircase.js"]
          resources: $k6Resources
          env:
            - {name: RATES, value: "$Rates"}
            - {name: PLATEAU_S, value: "$PlateauSec"}
            - {name: FLAT_RATE, value: "$FlatRate"}
            - {name: FLAT_S, value: "$FlatSec"}
            - {name: WARMUP_RATE, value: "$WarmupRate"}
            - {name: SCALE_RATE, value: "$ScaleRate"}
            - {name: SCALEUP_S, value: "$ScaleUpSec"}
          volumeMounts:
            - {name: scripts, mountPath: /scripts}
      volumes:
        - name: scripts
          configMap:
            name: k6-script
"@ | kubectl --context $ctx apply -f - | Out-Null
    Assert-Ok 'k6 job'
    kubectl --context $ctx wait job/k6 "--for=jsonpath={.status.ready}=1" --timeout=10m | Out-Null
    Assert-Ok 'k6 pod start'
    $wait = [Diagnostics.Stopwatch]::StartNew()
    while (-not ((kubectl --context $ctx logs job/k6) -match 'LOAD_START')) {
        if ($wait.Elapsed.TotalSeconds -gt 60) { throw 'k6 never started the load; see: kubectl logs job/k6' }
        Start-Sleep -Seconds 1
    }

    $tiers = @(@{n = 'warmup'; s = $PlateauSec }) + @($Rates.Split(',') | ForEach-Object { @{n = "rps$_"; s = $PlateauSec } })
    if ($FlatRate -gt 0) { $tiers += @{n = "flat$FlatRate"; s = $FlatSec } }
    if ($ScaleRate -gt 0) { $tiers += @{n = "scaleup$ScaleRate"; s = $ScaleUpSec }, @{n = "steady$ScaleRate"; s = 180 } }
    $total = ($tiers | ForEach-Object { $_.s } | Measure-Object -Sum).Sum

    $clock = [Diagnostics.Stopwatch]::StartNew()
    $cpu = @()
    $nextTop = 0
    while ($true) {
        $t = $clock.Elapsed.TotalSeconds
        $left = $t; $tier = 'after'; $into = 0
        foreach ($x in $tiers) { if ($left -lt $x.s) { $tier = $x.n; $into = [int]$left; break }; $left -= $x.s }

        $h = Get-HostCpu
        $cpu += $h
        [pscustomobject]@{time = Get-Date -Format 'HH:mm:ss'; tier = $tier; sec_in_tier = $into; host_cpu_pct = $h; ready_pods = kubectl --context $ctx get deploy fraud -o jsonpath='{.status.readyReplicas}' } |
            Export-Csv "$out\host.csv" -Append -NoTypeInformation

        if ($t -ge $nextTop) {
            $nextTop += 15
            # Samples from the first ~30 s of a tier still reflect the previous one (metrics lag).
            kubectl --context $ctx top pod -l app.kubernetes.io/instance=fraud --no-headers | ForEach-Object {
                $f = $_ -split '\s+'
                [pscustomobject]@{time = Get-Date -Format 'HH:mm:ss'; tier = $tier; sec_in_tier = $into; pod = $f[0]; cpu_m = [int]($f[1] -replace 'm'); mem_mi = [int]($f[2] -replace 'Mi') } |
                    Export-Csv "$out\pods.csv" -Append -NoTypeInformation
            }
        }

        $done = kubectl --context $ctx get job k6 -o jsonpath='{.status.succeeded}{.status.failed}'
        if ($done) { break }
        if ($t -gt $total + 120) { throw 'k6 did not finish in time' }
        Start-Sleep -Seconds 4
    }

    kubectl --context $ctx logs job/k6 | Set-Content "$out\k6.txt" -Encoding utf8
    kubectl --context $ctx get pod -l app.kubernetes.io/instance=fraud | Set-Content "$out\api-pod.txt" -Encoding utf8

    # Highest average over any window of 3 samples (about 15 s).
    $worst = 0
    for ($i = 0; $i -le $cpu.Count - 3; $i++) { $worst = [math]::Max($worst, ($cpu[$i..($i + 2)] | Measure-Object -Average).Average) }
    # No file when metrics were never available.
    $peak = if (Test-Path "$out\pods.csv") { (Import-Csv "$out\pods.csv" | ForEach-Object { [int]$_.mem_mi } | Measure-Object -Maximum).Maximum } else { 'n/a' }

    Get-Content "$out\k6.txt" | Select-String -Pattern '^SUMMARY' -Context 0, 20 | ForEach-Object { $_.Context.PostContext }
    Get-Content "$out\api-pod.txt"
    # First moment each ready-Pod count was seen.
    Import-Csv "$out\host.csv" | Group-Object ready_pods | ForEach-Object { $f = $_.Group[0]; "ready=$($_.Name) first at $($f.tier) +$($f.sec_in_tier)s ($($f.time))" }
    # Probe failures after startup, for every current API Pod.
    $events = @((kubectl --context $ctx get pods -l app.kubernetes.io/instance=fraud -o jsonpath='{.items[*].metadata.name}') -split ' ' | ForEach-Object {
            kubectl --context $ctx get events --field-selector "involvedObject.name=$_" -o custom-columns='POD:.involvedObject.name,COUNT:.count,REASON:.reason,MSG:.message' |
                Select-String 'Liveness|Readiness|Killing' | ForEach-Object { $_.Line }
        })
    "liveness/readiness events:"; if ($events) { $events } else { 'none' }
    Set-Content "$out\probe-events.txt" -Value $events -Encoding utf8
    "peak sampled memory: $peak Mi"
    if ($GkeTag) { 'host CPU: not measured on GKE' } else { "worst ~15 s host CPU: $([int]$worst) %" }
    if ($worst -ge 80) { 'DISCARD THIS RUN: host CPU reached 80 %' }
    "results: $out"
}
finally {
    Invoke-Chart @()  # HPA back on
}
