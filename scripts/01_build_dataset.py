#!/usr/bin/env python3
"""Build SG-DERSet and save it under data/sg_derset/.

Usage:
    python scripts/01_build_dataset.py [--config config.yaml]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gridfedx.config import load_config
from gridfedx.dataset import build_dataset, save_dataset, class_distribution


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    print(f"[GridFed-X] Building SG-DERSet (source={cfg.dataset.get('source')})...")
    ds = build_dataset(cfg)
    out_dir = cfg.output["data_dir"]
    save_dataset(ds, out_dir)

    print(f"  train flows: {ds.n_train}")
    print(f"  test  flows: {ds.n_test}")
    print("  train class distribution:")
    for cls, n in class_distribution(ds.y_train).items():
        print(f"    {cls:<12} {n}")
    print(f"[GridFed-X] Saved to {out_dir}/ (sg_derset.npz, sg_derset_meta.json)")


if __name__ == "__main__":
    main()
