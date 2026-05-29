"""GridFed-X: federated intrusion detection for smart-grid DER cybersecurity.

Modules
-------
features          canonical SG-DERSet feature schema + class/label maps
config            configuration loader
synthetic_generator  synthetic DER benign-flow generator
attack_injection  MITRE ATT&CK for ICS attack flow synthesis (7 categories)
ton_iot_loader    load + filter + label-map real TON_IoT flows
dataset           assemble SG-DERSet (build, encode, split, persist)
partition         Dirichlet non-IID partitioning across nodes
entropy           Shannon entropy node weights
model             local Random Forest wrapper + class-aligned proba
aggregation       FedAvg / entropy-weighted global ensemble
explainability    MDI feature importance from the aggregated forest
federated_sim     single-process federated simulation (rounds + dropout)
metrics           macro-averaged detection metrics
experiment        run the 4 paper configurations, emit tables + figures
"""

__version__ = "1.0.0"
