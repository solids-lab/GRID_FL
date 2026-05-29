"""Canonical SG-DERSet feature schema, class set, and TON_IoT label mapping.

SG-DERSet inherits the TON_IoT flow-level schema. We model on a curated
18-feature subset of flow statistics + protocol/port/state fields (identifier
columns such as IPs and timestamps are dropped, consistent with the paper's
privacy-preserving, generalisable feature set).
"""
from __future__ import annotations

# --- The 8 SG-DERSet classes (1 benign + 7 MITRE ATT&CK for ICS attacks) ---
CLASSES = [
    "Benign",
    "FDIA",
    "DDoS",
    "Scanning",
    "Ransomware",
    "Backdoor",
    "Injection",
    "Password",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# MITRE ATT&CK for ICS technique mapping (paper Section III-C).
ATTACK_TTP = {
    "Benign": "—",
    "FDIA": "T0831",       # Manipulation of Control
    "DDoS": "T0814",       # Denial of Service
    "Scanning": "T0846",   # Remote System Discovery
    "Ransomware": "T0886", # Remote Services
    "Backdoor": "T0839",   # Modify Program
    "Injection": "T0856",  # Spoof Reporting Message
    "Password": "T0812",   # Default Credentials
}

# DER industrial-protocol ports used for the Stage-1 protocol filter.
DER_PROTOCOL_PORTS = {
    "Modbus": [502],
    "DNP3": [20000],
    "IEC61850": [102],
}
DER_PORTS = [p for ports in DER_PROTOCOL_PORTS.values() for p in ports]

# --- Modeling feature schema -------------------------------------------------
# Numeric flow statistics.
NUMERIC_FEATURES = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "src_pkts",
    "dst_pkts",
    "src_ip_bytes",
    "dst_ip_bytes",
    "missed_bytes",
    "src_port",
    "dst_port",
    "dns_qclass",
    "dns_qtype",
    "dns_rcode",
    "http_request_body_len",
    "http_response_body_len",
]
# Categorical fields (label-encoded to integer codes for the RF).
CATEGORICAL_FEATURES = ["proto", "service", "conn_state"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES  # 18 modeling features
N_FEATURES = len(FEATURES)

# Stable integer codes for categorical levels so synthetic and TON_IoT paths
# (and every federated node) share one encoding.
PROTO_CODES = {"tcp": 0, "udp": 1, "icmp": 2, "-": 3}
SERVICE_CODES = {
    "-": 0, "dns": 1, "http": 2, "ssl": 3, "ftp": 4, "ssh": 5,
    "dhcp": 6, "smtp": 7, "modbus": 8, "dnp3": 9, "iec61850": 10,
}
CONN_STATE_CODES = {
    "-": 0, "S0": 1, "S1": 2, "SF": 3, "REJ": 4, "RSTO": 5, "RSTR": 6,
    "SH": 7, "OTH": 8, "S2": 9, "S3": 10, "RSTOS0": 11, "RSTRH": 12,
}
CATEGORICAL_CODES = {
    "proto": PROTO_CODES,
    "service": SERVICE_CODES,
    "conn_state": CONN_STATE_CODES,
}

# TON_IoT 'type' -> SG-DERSet class (paper: dos/xss -> DDoS; mitm -> FDIA).
TON_IOT_LABEL_MAP = {
    "normal": "Benign",
    "ddos": "DDoS",
    "dos": "DDoS",
    "xss": "DDoS",
    "mitm": "FDIA",
    "backdoor": "Backdoor",
    "injection": "Injection",
    "password": "Password",
    "ransomware": "Ransomware",
    "scanning": "Scanning",
}


# conn_state codes are upper-case; proto/service are lower-case.
_LOWERCASE_CATS = {"proto", "service"}


def encode_categorical(col_name: str, value) -> int:
    """Map a categorical level to its stable integer code (unknown -> 0)."""
    table = CATEGORICAL_CODES[col_name]
    key = str(value).strip()
    if col_name in _LOWERCASE_CATS:
        key = key.lower()
    return table.get(key, 0)
