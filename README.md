# Credit Card Fraud Detection with Autoencoders

Unsupervised anomaly detection on the [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data) dataset using a PyTorch autoencoder.

---

## Approach

The key idea is to train an autoencoder **exclusively on normal transactions**. The model learns to reconstruct legitimate patterns. At inference time, fraudulent transactions — never seen during training — produce a higher reconstruction error, which serves as the anomaly score.

This is a fully **unsupervised** approach: no fraud labels are used during training.

### Weighted Anomaly Score

Plain MSE treats all 30 features equally. A weighted variant is computed by assigning each feature a weight proportional to how much its reconstruction error differs between frauds and normal transactions:

```
w_i  =  max(0,  MSE_fraud_i  -  MSE_normal_i)

score(x)  =  Σ  w_i · (x_i - x̂_i)²
```

Weights are estimated on a held-out **validation set** to avoid data leakage on the test set.

---

## Results

Evaluated on a held-out test set (20% of the dataset, stratified). Threshold selected to maximise F1 on the fraud class.

| Model | F1 (Fraud) | Precision | Recall | ROC-AUC | Avg Precision |
|---|---|---|---|---|---|
| AE — MSE baseline | 0.56 | 0.44 | 0.77 | 0.938 | 0.534 |
| AE — Weighted MSE | **0.81** | **0.80** | **0.82** | 0.932 | **0.670** |

The weighted score raises F1 from 0.56 to **0.81** with no retraining — only a change in how the anomaly score is computed.

> Scalers are fit on the training split only (no val/test leakage); weights and the decision threshold are calibrated on the validation set.

---

## Architecture

```
Encoder:  30 → 20 → 10 → 5  (ReLU activations)
Decoder:   5 → 10 → 20 → 30
```

No Dropout or BatchNorm. For anomaly detection, the model must reconstruct normal transactions as precisely as possible — regularisation adds noise to reconstructions and weakens the anomaly signal.

---

## REST API

The model is deployed as a public REST API built with **FastAPI**, containerised with **Docker**, and served on **GCP Cloud Run** via GitHub Actions CI/CD.

**Live endpoint:** `https://fraud-api-d2kiv4fvwq-ew.a.run.app/docs`

**Interactive dashboard:** [credit-card-fraud-detection-with-autoencoders.streamlit.app](https://credit-card-fraud-detection-with-autoencoders.streamlit.app)

### Predict endpoint

```
POST /predict
```

Request body (JSON):
```json
{
  "Time": 0.0,
  "V1": -1.3598, "V2": -0.0728, "...",
  "V28": -0.021,
  "Amount": 149.62
}
```

Response:
```json
{
  "anomaly_score": 0.034521,
  "is_fraud": false,
  "threshold": 11.465872
}
```

`Time` and `Amount` are raw values — the API standardises them internally. `V1–V28` are passed as-is (already PCA-scaled in the dataset).

### Run locally with Docker

```bash
# 1. Generate scaler and threshold artifacts (requires creditcard.csv)
python save_artifacts.py

# 2. Build and start
docker compose up --build

# 3. Open interactive docs
http://localhost:8000/docs
```

---

## Kubernetes

The same API also runs on Kubernetes, packaged as a Helm chart. It was load tested on a local [kind](https://kind.sigs.k8s.io/) cluster and then, on 12 December 2026, on a GKE Autopilot cluster that Terraform created and destroyed within two hours. Cloud Run remains the live deployment.

```
caller -> Service -> 1 to 4 Pods (HPA on CPU)
Pod: accept backlog 16 -> at most 5 /predict requests running, else 503 -> model
     second process on :8081 -> /livez, /readyz
```

### Design decisions

- **Probes run in their own process.** When they shared the API port, a Pod at 400 requests per second (rps) failed its liveness probe and was restarted. The API now sends a heartbeat from its event loop to a second process. A busy Pod keeps passing; a frozen one leaves the Service and is then restarted.
- **A saturated Pod rejects instead of queueing.** With default settings, successful requests took over 3 seconds at 400 rps. The chart shortens the kernel accept queue to 16 and answers 503 when 5 predictions are already running. uvicorn's `--limit-concurrency` was dropped because it also counts idle keep-alive connections.
- **A rollout drops no requests.** Replacing a healthy Pod at 50 rps lost 2 to 3% of requests, because the old Pod stopped before the Service had stopped sending it traffic. A 5 second `preStop` sleep brought that to zero in three runs on kind.
- **Sizing from measurements, per environment.** kind: CPU request 300m, memory request 384Mi and limit 512Mi (measured peak about 320Mi), HPA target 100% of the request. GKE: 750m, 768Mi, HPA target 40%, up to 6 Pods. The reason is in the GKE results.

### Load test results on kind

[k6](https://k6.io/) with a fixed arrival rate and a new connection for every request. Latency is for successful requests and includes connection setup. "Other failures" are timeouts and connections slower than 100 ms. One run per row, on one laptop with 24 logical CPUs.

| Scenario | p95 / p99 | 503 | Other failures | Successful rps |
|---|---|---|---|---|
| 1 Pod, 100 rps | 4.5 / 5.4 ms | 0% | 0% | 100 |
| 1 Pod, 400 rps for 3 minutes | 36 / 53 ms | 45.6% | 0.01% | 218 |
| Autoscaling, 400 rps, first 90 s | 32 / 69 ms | 20.0% | 0.38% | 318 |
| Autoscaling, 400 rps, next 180 s | 7.0 / 13.6 ms | 0.04% | 0% | 400 |

In the autoscaling run all 4 Pods were ready 36 seconds after the load jumped. No Pod was restarted in any of these runs.

A broken image was also deployed on purpose, at 50 rps. The new Pod never became ready, the old one kept serving, and no request failed. `helm rollback` took 1.2 seconds.

### Load test results on GKE Autopilot

Same test, 400 rps, region europe-west1, the image that Cloud Run serves. One run per row. In the first and last rows k6 could not send every request, so the real overload was slightly worse.

| Scenario | p95 / p99 | 503 | Other failures | Successful rps |
|---|---|---|---|---|
| kind sizing (300m), 4 Pods | 197 / 332 ms | 17.2% | 7.3% | 302 |
| 750m, 4 Pods | 19 / 114 ms | 2.8% | 0.56% | 387 |
| 750m, up to 6 Pods | 11.7 / 54 ms | 0.88% | 0.07% | 396 |
| 750m, 1 Pod | 260 / 927 ms | 31.3% | 42.5% | 100 |

The laptop sizing did not carry over. At 100 rps a Pod used about 400m of CPU on GKE and 270m on the laptop, and on GKE it found little idle CPU beyond its request. Raising the request fixed most of it. The final setup still misses the 0.1% limit for 503 responses that the kind cluster meets.

With the final setup, 6 Pods were ready 70 seconds after the load jumped.

### Known limits

- Clients that reuse connections were not load tested.
- If the prediction threads deadlock while the event loop keeps running, liveness does not notice.
- CI only lints and renders the chart, so it cannot catch probe, resource or startup problems.
- With a minimum of one replica, GKE caused two short outages: Autopilot removed an underused node and the only Pod went with it. Production use needs at least two replicas and a PodDisruptionBudget.
- `maxInFlight` and `backlog` were tuned on kind only. On GKE a single overloaded Pod still times out on many requests.

### Run it on kind

Needs Docker, kind, kubectl and Helm.

```bash
kind create cluster --config kind/kind-config.yaml
docker build -t fraud-detector:local .
kind load docker-image fraud-detector:local --name fraud
helm upgrade --install fraud helm/fraud-detector -f helm/fraud-detector/values-kind.yaml
kubectl port-forward svc/fraud 8000:80
```

The node image is pinned to Kubernetes 1.34 because newer kubelets refuse cgroup v1 hosts.

The load test is a PowerShell script written for Windows. It also installs metrics-server, which autoscaling needs:

```powershell
.\loadtest\run.ps1 -Hpa -Rates "100" -PlateauSec 60 -ScaleRate 400
```

### Run it on GKE

This creates billed resources and a public, unauthenticated endpoint. `terraform-gke/` has its own state and CI never applies it.

```powershell
terraform -chdir=terraform-gke init
terraform -chdir=terraform-gke apply
gcloud container clusters get-credentials fraud --region europe-west1 --project fraud-detector-499714
.\loadtest\run.ps1 -Hpa -Rates "100" -PlateauSec 60 -ScaleRate 400 -ScaleUpSec 240 -GkeTag <commit sha>
.\terraform-gke\destroy.ps1
```

`destroy.ps1` deletes the Service first, because Terraform does not know about the load balancer GKE created for it. It exits with an error if a cluster, disk, address or forwarding rule is left.

---

## Project Structure

```
├── pytorch_model.ipynb   # main notebook
├── autoencoder.pt        # saved model weights
├── weights.npy           # saved feature weights
├── scaler.pkl            # fitted StandardScalers for Time and Amount
├── config.json           # threshold and feature order
├── save_artifacts.py     # generates scaler.pkl and config.json
├── requirements.txt      # pinned dependencies
├── Dockerfile            # CPU-only PyTorch image
├── docker-compose.yml    # single-command deploy
├── app/
│   ├── main.py           # FastAPI application
│   ├── probes.py         # Kubernetes probe server (separate process)
│   └── limit.py          # rejects requests above the in-flight limit
├── helm/fraud-detector/  # Helm chart
├── kind/                 # local cluster config
├── loadtest/             # k6 script and runner
├── terraform/            # Cloud Run infrastructure
├── terraform-gke/        # temporary GKE cluster and teardown script
└── tests/                # API, probe and limit tests
```

> `creditcard.csv` is not included in this repository due to file size. Download it from Kaggle (see Setup).

---

## Setup

### 1. Dataset

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data) and place it in the project folder.

### 2. Dependencies

```bash
pip install torch numpy pandas scikit-learn matplotlib
```

Or with conda:

```bash
conda install pytorch numpy pandas scikit-learn matplotlib -c pytorch
```

### 3. Run

Open `pytorch_model.ipynb` and run all cells.  
On the first run the model trains (~1 min) and saves `autoencoder.pt` and `weights.npy`.  
On subsequent runs the saved files are loaded automatically — set `FORCE_RETRAIN = True` to retrain from scratch.

---

## Notebook Structure

| Section | Description |
|---|---|
| Dataset | Load and inspect the data |
| Preprocessing | Standardise `Amount` and `Time`, three-way train/val/test split |
| Autoencoder Architecture | Model definition |
| Training | Train on normal transactions only, save/load checkpoint |
| Anomaly Score | MSE baseline → Weighted MSE |
| Evaluation | Classification report, confusion matrix |
| Explainability | Per-feature reconstruction error, permutation feature importance |

---

## Dataset

- **Source:** [ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data)
- 284,807 transactions over two days
- 492 frauds (0.17%) — highly imbalanced
- Features V1-V28: PCA components (anonymised); `Time` and `Amount` in original scale
