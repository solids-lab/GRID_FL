"""TON_IoT Network loader: filter to DER-compatible flows and map labels.

Implements Stage 1 of the SG-DERSet pipeline on the real TON_IoT Network
dataset. Download the Network CSV from:
    https://research.unsw.edu.au/projects/toniot-datasets
and point ``dataset.ton_iot_csv`` in config.yaml at it.

Construction (paper Section III-B):
  1. filter flows to DER communication profiles, and
  2. map TON_IoT attack ``type`` to the eight SG-DERSet classes
     (dos/xss -> DDoS; mitm -> FDIA; normal -> Benign; others direct).

The attack-injection augmentation (Section III-C) is applied separately in
``dataset`` so both the synthetic and TON_IoT paths share one assembly step.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import features as F

# TON_IoT placeholder token for absent values.
_NA_TOKENS = {"-", "", "nan", "NaN", "None"}


def _coerce_numeric(series: pd.Series) -> pd.Series:
    s = series.replace(list(_NA_TOKENS), 0)
    return pd.to_numeric(s, errors="coerce").fillna(0.0)


def load_ton_iot(csv_path: str, der_filter: str = "tcp_udp") -> pd.DataFrame:
    """Load TON_IoT Network CSV and return a SG-DERSet-schema frame.

    Parameters
    ----------
    csv_path : path to the TON_IoT Network CSV.
    der_filter : "tcp_udp" keeps all TCP/UDP flows (matches paper's 210,762
        result); "der_ports" applies the strict Modbus/DNP3/IEC61850 port filter.
    """
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.lstrip("﻿").strip().lower() for c in df.columns]

    if "type" not in df.columns:
        raise ValueError("TON_IoT CSV missing 'type' column; expected the Network dataset.")

    # --- label mapping -> 8 SG-DERSet classes ---
    df["label_class"] = df["type"].astype(str).str.strip().str.lower().map(F.TON_IOT_LABEL_MAP)
    df = df[df["label_class"].notna()].copy()

    # --- protocol / port filter ---
    proto = df.get("proto", pd.Series(["tcp"] * len(df))).astype(str).str.lower()
    if der_filter == "der_ports":
        dport = _coerce_numeric(df.get("dst_port", pd.Series(np.zeros(len(df)))))
        df = df[dport.isin(F.DER_PORTS)].copy()
    else:  # tcp_udp
        df = df[proto.isin(["tcp", "udp"])].copy()

    # --- project onto the SG-DERSet modeling schema ---
    out = {}
    for f in F.NUMERIC_FEATURES:
        out[f] = _coerce_numeric(df[f]) if f in df.columns else np.zeros(len(df))
    for f in F.CATEGORICAL_FEATURES:
        out[f] = (df[f].astype(str).str.strip() if f in df.columns
                  else pd.Series(["-"] * len(df))).values
    result = pd.DataFrame(out)
    result["label"] = df["label_class"].values
    return result.reset_index(drop=True)
