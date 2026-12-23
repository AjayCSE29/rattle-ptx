#!/usr/bin/env python3
"""Parse reproduce_paper.sh outputs into compact committed JSON summaries."""
import json
import re
import sys


def read(path):
    try:
        with open(path, errors="ignore") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def prov(text):
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Z_]+)=(.*)$", line.strip())
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def results(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("RESULT "):
            continue
        d = {}
        for tok in line.split()[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                d[k] = v
        kernel = d.pop("kernel", None)
        if kernel is None:
            continue
        rec = {}
        for k, v in d.items():
            try:
                rec[k] = float(v)
            except ValueError:
                rec[k] = v
        out[kernel] = rec
    return out


def baseline(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"^(fma|reduce|gemm)\s+(.*)$", line)
        if not m:
            continue
        ker, rest = m.group(1), m.group(2)
        rec = {}
        for tok in rest.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    rec[k] = float(v)
                except ValueError:
                    rec[k] = v
        out[ker] = rec
    return out


def build(host, bench_path, base_path, prov_path, git_sha):
    p = prov(read(prov_path))
    return {
        "host": host,
        "gpu": p.get("GPU", "unknown"),
        "driver": p.get("DRIVER", "unknown"),
        "ecc": p.get("ECC", "unknown"),
        "ptxas": p.get("PTXAS", "unknown"),
        "rustc": p.get("RUSTC", "unknown"),
        "cpu_model": p.get("CPU", "unknown"),
        "cpu_cores": p.get("CORES", "unknown"),
        "git_commit": git_sha,
        "rattle_commit": p.get("RATTLE", "n/a"),
        "benchmarks": results(read(bench_path)),
        "baseline": baseline(read(base_path)),
    }


if __name__ == "__main__":
    l4, h200, git_sha = sys.argv[1], sys.argv[2], sys.argv[3]
    l4j = build("L4", f"{l4}/bench.txt", f"{l4}/baseline.txt", f"{l4}/provenance.txt", git_sha)
    h200j = build("H200", f"{h200}/bench.txt", f"{h200}/baseline.txt", f"{h200}/provenance.txt", git_sha)
    with open("results/l4_summary.json", "w") as f:
        json.dump(l4j, f, indent=2)
        f.write("\n")
    with open("results/h200_summary.json", "w") as f:
        json.dump(h200j, f, indent=2)
        f.write("\n")
    print("wrote results/l4_summary.json and results/h200_summary.json")
