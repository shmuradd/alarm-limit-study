#!/usr/bin/env python3
"""Downloads the SCADA files of the Kelmarsh and Penmanshiel wind farms (Zenodo 16807551 and 16807304, CC BY 4.0, about 11 GB), checks every file against
the publisher's md5, and prints the STRUCTURE only: files, columns, rows, dates, share of empty cells. No signal value is printed, no detector is run."""
import hashlib, os, re, shutil, subprocess, sys, zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
K, P = "16807551", "16807304"
FILES = [(K, n, m) for n, m in [("Kelmarsh_SCADA_2016_3082.zip", "ca8efbb6dbcfae3516583937eb5b5402"), ("Kelmarsh_SCADA_2017_3083.zip", "c78263ee52ee0e48e2cb4bbaa1ba211a"), ("Kelmarsh_SCADA_2018_3084.zip", "972e5280172216a5fe76dcab19c741b0"),
    ("Kelmarsh_SCADA_2019_3085.zip", "14348a1572b722e1be10e53cd145c39a"), ("Kelmarsh_SCADA_2020_3086.zip", "e189e02da98f32e74acc72e8559ef0db"), ("Kelmarsh_SCADA_2021_4456.zip", "4e0ef3d65f067fd3d8f3d30e79ab01ae"),
    ("Kelmarsh_SCADA_2022_4457.zip", "b695d2b21cd5a236b2e690e0a43df5ab"), ("Kelmarsh_SCADA_2023_5961.zip", "685d9589347d1866f6f2cfe45b9af4f4"), ("Kelmarsh_SCADA_2024_5962.zip", "e9e3318f5b393d8596ff1801f8da0414")]] + [
    (P, "Penmanshiel_SCADA_" + n, m) for n, m in [("2016_WT01-10_3107.zip", "3819e1b2168b84da195b64e1e9d78b03"), ("2016_WT11-15_3107.zip", "92c30453d43a38e985af3e2e305eedd4"), ("2017_WT01-10_3114.zip", "c8279e34a5e33d688e2219aa9abab74e"),
    ("2017_WT11-15_3115.zip", "d41874e3d195e88506949492b5758cf6"), ("2018_WT01-10_3113.zip", "6389e5c4ea59d6565f6712db43a504ce"), ("2018_WT11-15_3116.zip", "7c40dc00df6d6301427213e15170b927"), ("2019_WT01-10_3112.zip", "78389603cb4ae20a6a9b878f5a84bc7b"),
    ("2019_WT11-15_3117.zip", "92747a976716c5f35d9ee6462958fd7a"), ("2020_WT01-10_3109.zip", "46f679f2e4ab3d69c04b31c8dc625106"), ("2020_WT11-15_3118.zip", "c73323f21451c08247dbdb5d1a1434a9"), ("2021_WT01-10_4460.zip", "7a0839cf3cd5e7044d6ab814fef3c43f"),
    ("2021_WT11-15_4461.zip", "f5804b90089ce4d50dc5117fda6f675c"), ("2022_WT01-10_4462.zip", "91351469cdeb3ca95be1a0414dcfec8f"), ("2022_WT11-15_4463.zip", "5f4743133a9cf65ad33de139b43f96b4"), ("2023_02_WT_01-10_5981.zip", "05ac6e90b516fa30db05dfe6361099a7"),
    ("2023_03_WT_01-10_5982.zip", "6fae49a3603dd2a503126e5e518eaf55"), ("2023_Q2_WT_01-10_5977.zip", "7ed1d095183469e399054695b8c4fb5e"), ("2023_Q3 Q4_WT_01-10_5973.zip", "f201240d4072dd4a5a8492725eb49787"), ("2023_WT_11-15_5964.zip", "813ad4635cf50b9d96b253ee53175086"), ("2024_WT_11-15_5966.zip", "e0a700cad1d45f4130272feaef244b12")]]
BASE = os.environ.get("FARM_BASE", "https://zenodo.org/records/")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def look(job):
    path, name = job; z = zipfile.ZipFile(path); cols, rows, first, last, seen, full, n = None, 0, None, None, set(), None, 0
    with z.open(name) as f:
        for line in f:
            if line.startswith(b"#"):
                if line.count(b",") > 20: cols = next(__import__("csv").reader([line.decode("utf-8-sig", "replace").strip().lstrip("# ")]))
                continue
            t = line[:19]; rows += 1; seen.add(t); first, last = min(first or t, t), max(last or t, t)
            if rows % 400 == 1 and cols:
                v = next(__import__("csv").reader([line.decode("utf-8", "replace").strip()])); full = full or [0] * len(cols); n += 1
                for i, x in enumerate(v[:len(cols)]): full[i] += x.strip() not in ("", "NaN", "nan")
    return os.path.basename(path), os.path.basename(name), cols, rows, len(seen), (first or b"").decode(), (last or b"").decode(), [x / max(n, 1) for x in full or []]


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); free = shutil.disk_usage(out).free / 1e9; print(f"free space {free:.0f} GB", flush=True)
    if free < 30: raise SystemExit("STOP: less than 30 GB free. Nothing was downloaded. Send this to Claude.")
    bad = []
    for i, (rec, n, m) in enumerate(FILES, 1):
        p = os.path.join(out, n.replace(" ", "_"))
        for _ in range(3):
            if os.path.exists(p) and md5(p) == m: break
            if os.path.exists(p) and _: os.remove(p)
            subprocess.run(["wget", "-q", "-c", "-O", p, f"{BASE}{rec}/files/{n.replace(' ', '%20')}?download=1"])
        ok = os.path.exists(p) and md5(p) == m; print(f"{i}/{len(FILES)} {'ok ' if ok else 'BAD'} {n}", flush=True); ok or bad.append(n)
    if bad: raise SystemExit(f"STOP: {len(bad)} files are not right: {bad}. Start the same command again.")
    jobs = [(os.path.join(out, n.replace(" ", "_")), e) for _, n, _ in FILES for e in zipfile.ZipFile(os.path.join(out, n.replace(" ", "_"))).namelist() if "Turbine_Data" in e and e.endswith(".csv")]; print(f"\n{len(jobs)} turbine files", flush=True); C = defaultdict(list)
    with ProcessPoolExecutor(6) as ex:
        for z, n, cols, rows, uniq, a, b, full in ex.map(look, jobs):
            print(f"{n[13:].replace('.csv', '')}: rows {rows}, unique times {uniq}, {a} to {b}, columns {len(cols or [])}, columns at least 95% filled {sum(x >= .95 for x in full)}", flush=True); C[z[:5]].append(dict(zip(cols or [], full)))
    for f, L in C.items():
        names = [c for c in L[0] if not re.search(r"(?i)\b(max|min|maximum|minimum|standard deviation|stddev|std)\b", c)]; k = {c: sum(d.get(c, 0) >= .95 for d in L) for c in names}; print(f"\n{f}: {len(names)} signals without max, min and spread; number of files (of {len(L)}) in which each is at least 95% filled"); print("; ".join(f"{c} [{v}]" for c, v in k.items()))


if __name__ == "__main__":
    main()
