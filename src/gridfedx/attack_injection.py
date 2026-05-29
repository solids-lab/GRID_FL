"""Attack injection engine (paper Section III-C).

Synthesises adversarial DER network flows for the seven MITRE ATT&CK for ICS
categories, each parameterised to reproduce the traffic signature described in
the paper. Each generator returns flows in the shared SG-DERSet schema with a
ground-truth class label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import features as F
from .synthetic_generator import empty_frame, finalize, _ephemeral_ports


def _der_dst_port(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.choice(F.DER_PORTS, size=n).astype(float)


def generate_fdia(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """FDIA / T0831: Modbus register manipulation. Atypical (elevated) source
    byte counts and packet rates from register-polling amplification. Kept
    close to benign polling so it remains the hardest class to separate."""
    cols = empty_frame(n)
    cols["service"] = np.array(["modbus"] * n, dtype=object)
    cols["dst_port"] = np.full(n, 502.0)
    cols["src_port"] = _ephemeral_ports(rng, n)
    cols["conn_state"] = np.array(["SF"] * n, dtype=object)
    cols["duration"] = rng.lognormal(mean=0.5, sigma=0.7, size=n)
    cols["src_bytes"] = rng.lognormal(mean=6.2, sigma=0.6, size=n)   # elevated
    cols["dst_bytes"] = rng.lognormal(mean=5.3, sigma=0.6, size=n)
    cols["src_pkts"] = rng.poisson(18, size=n) + 2                    # amplified
    cols["dst_pkts"] = rng.poisson(10, size=n) + 1
    return finalize(cols, "FDIA", n)


def generate_ddos(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """DDoS / T0814: SYN/UDP flood. Minimal durations, high destination packet
    counts, half-open connection states."""
    cols = empty_frame(n)
    is_udp = rng.random(n) < 0.4
    cols["proto"] = np.where(is_udp, "udp", "tcp").astype(object)
    cols["conn_state"] = np.where(is_udp, "S0",
                          rng.choice(["S0", "REJ"], size=n)).astype(object)
    cols["dst_port"] = _der_dst_port(rng, n)
    cols["src_port"] = _ephemeral_ports(rng, n)
    cols["duration"] = rng.exponential(0.002, size=n)               # ~0
    cols["src_bytes"] = rng.choice([0.0, 40.0], size=n, p=[0.7, 0.3])
    cols["dst_bytes"] = np.zeros(n)
    cols["src_pkts"] = np.ones(n)
    cols["dst_pkts"] = rng.poisson(120, size=n) + 20                 # high
    return finalize(cols, "DDoS", n)


def generate_scanning(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Scanning / T0846: sequential port/host sweep, zero payload bytes."""
    cols = empty_frame(n)
    cols["conn_state"] = rng.choice(["S0", "REJ", "RSTO"], size=n).astype(object)
    cols["dst_port"] = rng.integers(1, 10000, size=n).astype(float)  # sweep
    cols["src_port"] = _ephemeral_ports(rng, n)
    cols["duration"] = rng.exponential(0.005, size=n)
    cols["src_bytes"] = np.zeros(n)                                  # zero payload
    cols["dst_bytes"] = np.zeros(n)
    cols["src_pkts"] = np.ones(n)
    cols["dst_pkts"] = rng.choice([0.0, 1.0], size=n, p=[0.6, 0.4])
    return finalize(cols, "Scanning", n)


def generate_ransomware(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Ransomware / T0886: lateral movement, large source byte counts, extended
    connection durations preceding simulated encryption."""
    cols = empty_frame(n)
    cols["conn_state"] = np.array(["SF"] * n, dtype=object)
    cols["service"] = np.array(["-"] * n, dtype=object)
    cols["dst_port"] = rng.choice([445.0, 139.0, 3389.0], size=n)    # SMB/RDP
    cols["src_port"] = _ephemeral_ports(rng, n)
    cols["duration"] = rng.lognormal(mean=3.5, sigma=0.8, size=n)    # extended
    cols["src_bytes"] = rng.lognormal(mean=10.0, sigma=0.8, size=n)  # large
    cols["dst_bytes"] = rng.lognormal(mean=6.0, sigma=0.7, size=n)
    cols["src_pkts"] = rng.poisson(200, size=n) + 20
    cols["dst_pkts"] = rng.poisson(50, size=n) + 5
    return finalize(cols, "Ransomware", n)


def generate_backdoor(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Backdoor / T0839: persistent low-rate sessions on anomalous destination
    ports, regular timing, small non-zero payloads."""
    cols = empty_frame(n)
    cols["conn_state"] = rng.choice(["SF", "S1"], size=n).astype(object)
    cols["dst_port"] = rng.choice([4444.0, 8080.0, 31337.0, 1337.0, 5555.0], size=n)
    cols["src_port"] = _ephemeral_ports(rng, n)
    cols["duration"] = rng.lognormal(mean=2.5, sigma=0.5, size=n)    # persistent
    cols["src_bytes"] = rng.lognormal(mean=3.5, sigma=0.4, size=n)   # small
    cols["dst_bytes"] = rng.lognormal(mean=3.5, sigma=0.4, size=n)
    cols["src_pkts"] = rng.poisson(3, size=n) + 1                    # low rate
    cols["dst_pkts"] = rng.poisson(3, size=n) + 1
    return finalize(cols, "Backdoor", n)


def generate_injection(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Injection / T0856: DNP3 application-layer flows with source byte counts
    inconsistent with expected response sizes (spoofed reporting messages)."""
    cols = empty_frame(n)
    cols["service"] = np.array(["dnp3"] * n, dtype=object)
    cols["dst_port"] = np.full(n, 20000.0)
    cols["src_port"] = _ephemeral_ports(rng, n)
    cols["conn_state"] = np.array(["SF"] * n, dtype=object)
    cols["duration"] = rng.lognormal(mean=0.6, sigma=0.9, size=n)
    # Inconsistent / inflated source bytes relative to small responses.
    cols["src_bytes"] = rng.lognormal(mean=7.5, sigma=1.2, size=n)
    cols["dst_bytes"] = rng.lognormal(mean=4.0, sigma=0.5, size=n)
    cols["src_pkts"] = rng.poisson(12, size=n) + 1
    cols["dst_pkts"] = rng.poisson(4, size=n) + 1
    return finalize(cols, "Injection", n)


def generate_password(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Password / T0812: repeated SSH(22)/Telnet(23) auth attempts from a single
    source against DER management interfaces."""
    cols = empty_frame(n)
    cols["service"] = np.where(rng.random(n) < 0.6, "ssh", "-").astype(object)
    cols["dst_port"] = rng.choice([22.0, 23.0], size=n, p=[0.6, 0.4])
    # Single source: low-variance source port band.
    cols["src_port"] = (40000 + rng.integers(0, 200, size=n)).astype(float)
    cols["conn_state"] = rng.choice(["REJ", "RSTO", "SF"], size=n, p=[0.5, 0.3, 0.2]).astype(object)
    cols["duration"] = rng.exponential(0.3, size=n)                  # short
    cols["src_bytes"] = rng.lognormal(mean=3.0, sigma=0.5, size=n)   # small creds
    cols["dst_bytes"] = rng.lognormal(mean=3.0, sigma=0.5, size=n)
    cols["src_pkts"] = rng.poisson(4, size=n) + 1
    cols["dst_pkts"] = rng.poisson(3, size=n) + 1
    return finalize(cols, "Password", n)


ATTACK_GENERATORS = {
    "FDIA": generate_fdia,
    "DDoS": generate_ddos,
    "Scanning": generate_scanning,
    "Ransomware": generate_ransomware,
    "Backdoor": generate_backdoor,
    "Injection": generate_injection,
    "Password": generate_password,
}


def inject_attacks(class_counts: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Generate the requested number of flows for each attack category."""
    frames = []
    for cls, gen in ATTACK_GENERATORS.items():
        n = int(class_counts.get(cls, 0))
        if n > 0:
            frames.append(gen(n, rng))
    return pd.concat(frames, ignore_index=True)
