# GridFed-X

End-to-end **federated intrusion detection framework for smart-grid DER cybersecurity**,
implementing the paper *"GridFed-X: An End-to-End Federated Intrusion Detection
Framework with Realistic Attack Generation and Explainable AI for Smart Grid DER
Cybersecurity."*

It reproduces all four modules from the paper and the experiments behind
**Table III**, **Fig. 3** (convergence), and **Fig. 4** (MDI explainability):

| Paper module | Code |
|---|---|
| Stage 1 — DER traffic corpus (TON_IoT filter / synthetic generator) | `src/gridfedx/ton_iot_loader.py`, `synthetic_generator.py` |
| Stage 2 — MITRE ATT&CK for ICS attack injection (7 categories) | `src/gridfedx/attack_injection.py` |
| Stage 2 — SG-DERSet assembly + Dirichlet non-IID partitioning | `src/gridfedx/dataset.py`, `partition.py` |
| Stage 3 — Local RF + entropy-weighted federated aggregation | `src/gridfedx/model.py`, `entropy.py`, `aggregation.py` |
| Stage 4 — MDI explainability layer | `src/gridfedx/explainability.py` |
| 10-node Flower / Docker testbed | `flower/`, `docker/` |

---

## 1. Quickstart (fast simulation — no dataset download needed)

```bash
make install            # create .venv and install deps
make dataset            # build SG-DERSet (synthetic, ~15k flows by default)
make experiment         # run the 4 configs -> results/ (Table III, Fig 3, Fig 4)
make test               # core invariant tests
```

> On macOS, if `make` prints an Xcode-license error, either run
> `sudo xcodebuild -license accept` once, or just call the scripts directly:
> `.venv/bin/python scripts/01_build_dataset.py`, etc.

Outputs land in `results/`:

- `table3.md` — detection performance comparison (Centralized / Local Only / FedAvg / GridFed-X)
- `fig3_convergence.png` — macro-F1 over 20 federated rounds
- `fig4_mdi.png` — top-10 MDI feature importances from the aggregated forest
- `classification_report_gridfedx.txt` — per-class precision/recall/F1
- `results.json` — all numbers, plus per-node sample counts and Shannon entropies

The four configurations compared (paper Section V):

1. **Centralized RF** — upper bound, all training data at one server.
2. **Local Only** — uniform ensemble of 10 independent node models.
3. **FedAvg** — data-volume-weighted federated aggregation (baseline).
4. **GridFed-X (ours)** — entropy-weighted aggregation + MDI explainability.

---

## 2. Reproducing the paper with the real TON_IoT dataset

SG-DERSet is **derived from TON_IoT** (paper Section III-B). To build it from the
real corpus instead of the synthetic generator:

1. Download the **TON_IoT Network** dataset:
   https://research.unsw.edu.au/projects/toniot-datasets
   (use the *Network* data — e.g. `Train_Test_Network.csv`).
2. Put the CSV at `data/raw/Train_Test_Network.csv`.
3. In `config.yaml` set:
   ```yaml
   dataset:
     source: ton_iot
     ton_iot_csv: data/raw/Train_Test_Network.csv
     ton_iot_filter: tcp_udp     # matches the paper's 210,762-flow result
   ```
4. Rebuild and re-run:
   ```bash
   make clean && make dataset && make experiment
   ```

The loader (Stage 1) filters TON_IoT flows and maps its `type` labels to the
eight SG-DERSet classes exactly as the paper specifies
(`dos`/`xss` → DDoS, `mitm` → FDIA, `normal` → Benign, others direct).
Set `ton_iot_filter: der_ports` for the strict Modbus(502)/DNP3(20000)/IEC 61850(102)
port filter instead.

> **Note on numbers.** With the synthetic generator the classes are cleaner than
> real traffic, so all methods score higher (~0.99 macro-F1) than the paper's
> ~0.94. The *ordering and behaviour* still match the paper: GridFed-X > FedAvg
> in macro-F1 and recall, GridFed-X > Local Only, all below the Centralized
> upper bound, and FDIA is the hardest class. The gap widens on the real TON_IoT
> corpus and under stronger non-IID (lower `dirichlet_beta`).

---

## 3. The 8 SG-DERSet classes (MITRE ATT&CK for ICS)

| Class | TTP | Traffic signature synthesised |
|---|---|---|
| Benign | — | DER polling on Modbus/DNP3/IEC 61850 |
| FDIA | T0831 | elevated source bytes + packet rate (register-polling amplification) |
| DDoS | T0814 | minimal-duration SYN/UDP floods, high dst packet counts |
| Scanning | T0846 | sequential port sweeps, zero payload |
| Ransomware | T0886 | long-duration high-volume lateral movement |
| Backdoor | T0839 | persistent low-rate sessions on anomalous ports |
| Injection | T0856 | DNP3 flows with inconsistent source byte counts |
| Password | T0812 | repeated SSH(22)/Telnet(23) auth attempts |

---

## 4. The 10-node Docker + Flower testbed (paper Section V)

The literal testbed: 1 aggregation server + 10 DER client containers on a Docker
network, using the [Flower](https://flower.ai) framework with the custom
entropy-weighted strategy in `flower/strategy.py`.

```bash
make dataset                                   # build SG-DERSet on the host first
docker compose -f docker/docker-compose.yml up --build
```

Each client trains its local RF on a private SG-DERSet shard and transmits only
the serialised forest + 8-bin class histogram (never raw flows). The server
computes Shannon-entropy weights, aggregates, runs MDI, and broadcasts the
global model each round.

Run the FedAvg baseline instead of GridFed-X:

```bash
GRIDFEDX_STRATEGY=fedavg docker compose -f docker/docker-compose.yml up --build
```

You can also smoke-test the Flower path without Docker:

```bash
cd flower
NUM_ROUNDS=2 MIN_CLIENTS=3 SERVER_ADDRESS=0.0.0.0:8089 python server.py &
for i in 0 1 2; do NODE_ID=$i SERVER_ADDRESS=127.0.0.1:8089 python client.py & done
wait
```

---

## 5. Configuration

All knobs live in `config.yaml`: dataset source/size, `dirichlet_beta`,
number of nodes, rounds, node dropout, and RF hyperparameters. The defaults
follow the paper's results section (50 trees, depth 15, β = 0.5, 20 rounds,
20% node dropout). To match the methodology section's RF (100 trees, depth 20),
edit `model.n_estimators`/`model.max_depth`.

## 6. Project layout

```
config.yaml              all experiment parameters
src/gridfedx/            the framework (dataset, federated core, MDI)
scripts/                 01_build_dataset.py, 02_run_experiment.py
flower/                  Flower server, client, entropy-weighted strategy
docker/                  Dockerfile + 10-node docker-compose
tests/                   core invariant tests
results/                 generated tables and figures
data/raw/                drop the TON_IoT CSV here
```
