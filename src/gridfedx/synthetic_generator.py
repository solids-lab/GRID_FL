"""Synthetic DER benign-flow generator.

Produces benign smart-grid DER network flows over Modbus / DNP3 / IEC 61850,
using the canonical SG-DERSet feature schema. Used when no real TON_IoT corpus
is available, so the full GridFed-X pipeline can run end-to-end immediately.

All synthesised flows (benign here, attacks in ``attack_injection``) share the
same schema and the stable categorical encodings from ``features``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import features as F


def empty_frame(n: int) -> dict:
    """Allocate a column dict with zero-filled numeric defaults for n flows."""
    cols = {f: np.zeros(n, dtype=float) for f in F.NUMERIC_FEATURES}
    cols["proto"] = np.array(["tcp"] * n, dtype=object)
    cols["service"] = np.array(["-"] * n, dtype=object)
    cols["conn_state"] = np.array(["SF"] * n, dtype=object)
    return cols


def ip_bytes(byte_counts: np.ndarray, pkts: np.ndarray) -> np.ndarray:
    """Layer-3 byte total = payload bytes + ~40B header overhead per packet."""
    return byte_counts + pkts * 40.0


def finalize(cols: dict, label: str, n: int) -> pd.DataFrame:
    """Derive ip_bytes, set the label, and return a schema-complete frame."""
    cols["src_ip_bytes"] = ip_bytes(cols["src_bytes"], cols["src_pkts"])
    cols["dst_ip_bytes"] = ip_bytes(cols["dst_bytes"], cols["dst_pkts"])
    df = pd.DataFrame(cols)
    # Guarantee every modeling column exists and is finite/non-negative.
    for f in F.NUMERIC_FEATURES:
        df[f] = np.clip(np.nan_to_num(df[f].astype(float)), 0, None)
    df["label"] = label
    return df[F.FEATURES + ["label"]]


def _ephemeral_ports(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(1024, 65535, size=n).astype(float)


def generate_benign(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Benign DER polling traffic: established sessions on industrial ports."""
    cols = empty_frame(n)
    # DER service/port profile: Modbus 502, DNP3 20000, IEC 61850 102.
    choice = rng.choice(["Modbus", "DNP3", "IEC61850"], size=n, p=[0.5, 0.3, 0.2])
    dst_port = np.where(choice == "Modbus", 502,
                np.where(choice == "DNP3", 20000, 102)).astype(float)
    service = np.where(choice == "Modbus", "modbus",
                np.where(choice == "DNP3", "dnp3", "iec61850")).astype(object)
    cols["dst_port"] = dst_port
    cols["service"] = service
    cols["src_port"] = _ephemeral_ports(rng, n)
    cols["proto"] = np.where(rng.random(n) < 0.9, "tcp", "udp").astype(object)
    cols["conn_state"] = np.where(rng.random(n) < 0.95, "SF", "S1").astype(object)
    # Regular, modest polling exchanges.
    cols["duration"] = rng.lognormal(mean=0.4, sigma=0.7, size=n)
    cols["src_bytes"] = rng.lognormal(mean=5.0, sigma=0.6, size=n)   # ~150 B
    cols["dst_bytes"] = rng.lognormal(mean=5.3, sigma=0.6, size=n)
    cols["src_pkts"] = rng.poisson(6, size=n) + 1
    cols["dst_pkts"] = rng.poisson(6, size=n) + 1
    return finalize(cols, "Benign", n)
