"""Synthetic data with the TON-IoT network schema, for tests and CI only.

It is NOT a substitute for the real dataset; it only lets the whole pipeline run end to end
without the 30 MB CSV. Attacks get distinctive ports/timestamps on purpose, so the leakage
stage has a shortcut to detect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ATTACKS = ["backdoor", "ddos", "dos", "injection", "mitm", "password", "ransomware", "scanning", "xss"]


def make(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    normal = rng.random(n) < 0.3
    types = np.where(normal, "normal", rng.choice(ATTACKS, size=n))
    t_idx = np.array([0 if t == "normal" else ATTACKS.index(t) + 1 for t in types])
    dup = rng.random(n) < 0.08
    df = pd.DataFrame({
        "ts": 1_550_000_000 + t_idx * 10_000 + rng.integers(0, 5000, n),
        "src_ip": [f"192.168.1.{x}" for x in rng.integers(1, 40, n)],
        "src_port": np.where(normal, rng.integers(1024, 65535, n), 40000 + t_idx * 7),
        "dst_ip": [f"192.168.1.{x}" for x in rng.integers(1, 15, n)],
        "dst_port": np.where(normal, rng.choice([80, 443, 53], n), rng.choice([80, 21, 22, 4444], n)),
        "proto": rng.choice(["tcp", "udp", "icmp"], n, p=[0.6, 0.35, 0.05]),
        "service": rng.choice(["-", "dns", "http", "ssl", "ftp"], n),
        "duration": np.abs(rng.normal(1 + t_idx * 0.3, 1, n)),
        "src_bytes": rng.poisson(200 + 40 * t_idx),
        "dst_bytes": rng.poisson(300 + 10 * t_idx),
        "conn_state": rng.choice(["SF", "S0", "REJ", "OTH"], n),
        "missed_bytes": rng.poisson(0.2, n),
        "src_pkts": rng.poisson(3 + t_idx),
        "src_ip_bytes": rng.poisson(250 + 30 * t_idx),
        "dst_pkts": rng.poisson(3, n),
        "dst_ip_bytes": rng.poisson(350, n),
        "dns_query": rng.choice(["-", "example.com", "a.b.c"], n),
        "dns_qclass": rng.choice([0, 1], n), "dns_qtype": rng.choice([0, 1, 28], n),
        "dns_rcode": rng.choice([0, 3], n),
        "dns_AA": rng.choice(["-", "T", "F"], n), "dns_RD": rng.choice(["-", "T", "F"], n),
        "dns_RA": rng.choice(["-", "T", "F"], n), "dns_rejected": rng.choice(["-", "T", "F"], n),
        "ssl_version": rng.choice(["-", "TLSv12"], n), "ssl_cipher": rng.choice(["-", "AES"], n),
        "ssl_resumed": rng.choice(["-", "T", "F"], n), "ssl_established": rng.choice(["-", "T", "F"], n),
        "ssl_subject": "-", "ssl_issuer": "-",
        "http_trans_depth": rng.choice(["-", "1", "2"], n), "http_method": rng.choice(["-", "GET", "POST"], n),
        "http_uri": rng.choice(["-", "/", "/login"], n), "http_version": rng.choice(["-", "1.1"], n),
        "http_request_body_len": rng.poisson(5, n), "http_response_body_len": rng.poisson(50, n),
        "http_status_code": rng.choice([0, 200, 404], n), "http_user_agent": "-",
        "http_orig_mime_types": "-", "http_resp_mime_types": "-",
        "weird_name": rng.choice(["-", "bad_TCP_checksum"], n), "weird_addl": "-",
        "weird_notice": rng.choice(["-", "F"], n),
        "label": (~normal).astype(int), "type": types,
    })
    return pd.concat([df, df[dup]], ignore_index=True)  # inject exact duplicates like the real file


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic_ton_iot.csv"
    make(int(sys.argv[2]) if len(sys.argv) > 2 else 3000).to_csv(out, index=False)
    print("wrote", out)
