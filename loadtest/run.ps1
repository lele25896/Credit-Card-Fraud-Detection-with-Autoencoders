# Measuring run on the kind cluster "fraud": HPA off, 1 replica, k6 as a Job on the loadgen node.
# Needs the image already loaded: kind load docker-image fraud-detector:local --name fraud
# Example: .\loadtest\run.ps1 -Rates "10,25,50" -PlateauSec 120 -FlatRate 25 -FlatSec 300
param(
    [string]$Rates = '10,25,50',
    [int]$PlateauSec = 120,
    [int]$FlatRate = 0,
    [int]$FlatSec = 300,
    [int]$WarmupRate = 5
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$ctx = 'kind-fraud'
$out = Join-Path $PSScriptRoot ('results\' + (Get-Date -Format 'yyyyMMdd-HHmmss'))

function Assert-Ok($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed" } }
function Invoke-Chart([string[]]$extra) {
    helm --kube-context $ctx upgrade --install fraud "$root\helm\fraud-detector" -f "$root\helm\fraud-detector\values-kind.yaml" --wait --timeout 4m @extra | Out-Null
    Assert-Ok 'helm install of the API'
}
function Get-HostCpu {
    # Hypervisor counter: the ordinary Windows CPU counter does not include the WSL2 VM. Class name is locale-independent.
    (Get-CimInstance Win32_PerfFormattedData_HvStats_HyperVHypervisorLogicalProcessor -Filter "Name='_Total'").PercentTotalRunTime
}

# --kubelet-insecure-tls: kind kubelets use self-signed certificates. Local test cluster only.
helm --kube-context $ctx upgrade --install metrics-server metrics-server --repo https://kubernetes-sigs.github.io/metrics-server/ --version 3.14.0 -n kube-system --set 'args={--kubelet-insecure-tls}' --wait --timeout 4m | Out-Null
Assert-Ok 'metrics-server install'

New-Item -ItemType Directory -Force $out | Out-Null
try {
    Invoke-Chart @('--set', 'hpa.enabled=false')
    # Fresh Pod, so the memory peak belongs to this run.
    kubectl --context $ctx rollout restart deployment/fraud | Out-Null
    kubectl --context $ctx rollout status deployment/fraud --timeout=4m | Out-Null
    Assert-Ok 'rollout'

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
    spec:
      restartPolicy: Never
      nodeSelector:
        role: loadgen
      containers:
        - name: k6
          image: grafana/k6:2.4.0
          args: ["run", "--quiet", "/scripts/staircase.js"]
          env:
            - {name: RATES, value: "$Rates"}
            - {name: PLATEAU_S, value: "$PlateauSec"}
            - {name: FLAT_RATE, value: "$FlatRate"}
            - {name: FLAT_S, value: "$FlatSec"}
            - {name: WARMUP_RATE, value: "$WarmupRate"}
          volumeMounts:
            - {name: scripts, mountPath: /scripts}
      volumes:
        - name: scripts
          configMap:
            name: k6-script
"@ | kubectl --context $ctx apply -f - | Out-Null
    Assert-Ok 'k6 job'
    kubectl --context $ctx wait pod -l job-name=k6 --for=condition=Ready --timeout=4m | Out-Null
    Assert-Ok 'k6 pod start'
    $wait = [Diagnostics.Stopwatch]::StartNew()
    while (-not ((kubectl --context $ctx logs job/k6) -match 'LOAD_START')) {
        if ($wait.Elapsed.TotalSeconds -gt 60) { throw 'k6 never started the load; see: kubectl logs job/k6' }
        Start-Sleep -Seconds 1
    }

    $tiers = @(@{n = 'warmup'; s = $PlateauSec }) + @($Rates.Split(',') | ForEach-Object { @{n = "rps$_"; s = $PlateauSec } })
    if ($FlatRate -gt 0) { $tiers += @{n = "flat$FlatRate"; s = $FlatSec } }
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
        [pscustomobject]@{time = Get-Date -Format 'HH:mm:ss'; tier = $tier; sec_in_tier = $into; host_cpu_pct = $h } |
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
    $peak = (Import-Csv "$out\pods.csv" | ForEach-Object { [int]$_.mem_mi } | Measure-Object -Maximum).Maximum

    Get-Content "$out\k6.txt" | Select-String -Pattern '^SUMMARY' -Context 0, 20 | ForEach-Object { $_.Context.PostContext }
    Get-Content "$out\api-pod.txt"
    # Probe failures after startup, for the current API Pod.
    $name = (kubectl --context $ctx get pods -l app.kubernetes.io/instance=fraud -o jsonpath='{.items[0].metadata.name}')
    $events = kubectl --context $ctx get events --field-selector "involvedObject.name=$name" -o custom-columns='COUNT:.count,REASON:.reason,MSG:.message' |
        Select-String 'Liveness|Readiness|Killing' | ForEach-Object { $_.Line }
    "liveness/readiness events:"; if ($events) { $events } else { 'none' }
    Set-Content "$out\probe-events.txt" -Value @($events) -Encoding utf8
    "peak sampled memory: $peak Mi"
    "worst ~15 s host CPU: $([int]$worst) %"
    if ($worst -ge 80) { 'DISCARD THIS RUN: host CPU reached 80 %' }
    "results: $out"
}
finally {
    Invoke-Chart @()  # HPA back on
}
