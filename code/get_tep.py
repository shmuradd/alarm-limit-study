#!/usr/bin/env python3
"""Read only the runs we need from the Reinartz et al. (2021) multimode TEP files (doi:10.11583/DTU.13385936).

The files are never downloaded whole: h5py reads them through HTTP range requests.
Output: data/raw/reinartz/mode{M}_idv{F:02d}.npz with X (runs, samples, 54) float32, run numbers and fault size.
Per the public loader github.com/eddardd/tep-domain-adaptation: column 0 is time, the fault starts at sample 600.
Safe to stop and restart: finished faults are skipped.
"""
import argparse, collections, io, os, shutil, sys, time
import h5py, numpy as np, requests

URL = {1: 26003087, 2: 26003162, 3: 26003492, 4: 26024015, 5: 26028068, 6: 26034659}
BASE = os.environ.get("TEP_BASE", "https://data.dtu.dk/ndownloader/files/")


class RemoteFile(io.RawIOBase):
    """Read-only, seekable view of a remote file with a small block cache."""
    def __init__(self, url, block=1 << 20, keep=64):
        self.src, self.block, self.keep = url, block, keep
        self.pos, self.cache, self.fetched, self.url = 0, collections.OrderedDict(), 0, url
        self.s = requests.Session()
        r = self._get(0, 0); self.size = int(r.headers["Content-Range"].split("/")[1])

    def _get(self, a, b):
        err = None
        for k in range(6):
            try:
                with self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, stream=True, timeout=60) as r:
                    if r.status_code == 200:
                        sys.exit("STOP: the server ignores partial reads. Nothing was downloaded. Send this message to Claude.")
                    if r.status_code == 206:
                        self.url = r.url; r.body = r.content
                        if len(r.body) == b - a + 1 and r.headers.get("Content-Range", "").startswith(f"bytes {a}-{b}/"): return r
                        err = "short answer"
                    else: err = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                err = type(e).__name__
            self.url = self.src; time.sleep(2 ** k)            # temporary links expire: go back to the original address
        sys.exit(f"STOP: download failed after 6 tries ({err}). Run the same command again later.")

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0):
        self.pos = o if w == 0 else (self.pos + o if w == 1 else self.size + o); return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0: return 0
        first, last = self.pos // self.block, (self.pos + n - 1) // self.block
        missing = [i for i in range(first, last + 1) if i not in self.cache]
        got = {i: self.cache[i] for i in range(first, last + 1) if i in self.cache}
        if missing:
            a = missing[0] * self.block; b = min((missing[-1] + 1) * self.block, self.size) - 1
            d = self._get(a, b).body; self.fetched += len(d)
            for j, i in enumerate(range(missing[0], missing[-1] + 1)):
                got[i] = d[j * self.block:(j + 1) * self.block]; self.cache[i] = got[i]
        for i in range(first, last + 1): self.cache.move_to_end(i) if i in self.cache else None
        while len(self.cache) > self.keep: self.cache.popitem(last=False)
        data = b"".join(got[i] for i in range(first, last + 1)); o = self.pos - first * self.block
        buf[:n] = data[o:o + n]; self.pos += n; return n


BAD = (KeyError, OSError, RuntimeError, ValueError)


def good(X):                             # finite values and the clock runs 0, 0.05, 0.10 ... hours, so no block is misplaced
    return np.isfinite(X).all() and np.abs(X[..., 0] - 0.05 * np.arange(X.shape[-2])).max() < 0.3


def persistent(R, job, tries=3):         # repeat a failed read with an empty cache, so a transfer glitch is not mistaken for a damaged file
    for k in range(tries):
        h = None
        try:
            h = h5py.File(R, "r"); return job(h)
        except BAD as e:
            err = e; R.cache.clear(); time.sleep(3 * k)
        finally:
            try:
                if h is not None: h.close()
            except BAD: pass
    raise err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", type=int, nargs="+", default=[1, 2, 3]); ap.add_argument("--faults", type=int, nargs="+", default=list(range(1, 29)))
    ap.add_argument("--runs", type=int, default=50); ap.add_argument("--samples", type=int, default=1200)
    ap.add_argument("--out", default=os.path.join(os.environ.get("KF_ROOT", "."), "data/raw/reinartz")); ap.add_argument("--min_free_gb", type=float, default=50)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    problems = []
    for m in a.modes:
        R = RemoteFile(f"{BASE}{URL[m]}"); print(f"\nMODE {m}: file {R.size/1e9:.1f} GB on the server", flush=True)
        for f in a.faults:
            out = os.path.join(a.out, f"mode{m}_idv{f:02d}.npz")
            if os.path.exists(out):
                try: ok = good(np.load(out)["X"])
                except Exception: ok = False
                print(f"  fault {f:2d}: already there, " + ("checked" if ok else "but damaged, reading it again"), flush=True)
                if ok: continue
            if shutil.disk_usage(a.out).free < a.min_free_gb * 1e9: sys.exit(f"STOP: less than {a.min_free_gb} GB free on the disk.")
            t = time.time(); b0 = R.fetched; base = f"Mode{m}/SingleFault/SimulationCompleted/IDV{f}"

            def listing(h):
                if base not in h: return None, []
                size = next((s for s in (100, 75, 50, 25) if f"Mode{m}_IDVInfo_{f}_{s}" in h[base]), None)
                return size, sorted((k for k in h[f"{base}/Mode{m}_IDVInfo_{f}_{size}"] if k.startswith("Run")), key=lambda k: int(k[3:])) if size else []
            try: size, names = persistent(R, listing)
            except BAD as e: problems.append(f"mode {m} fault {f}: list of runs unreadable"); print(f"  fault {f:2d}: UNREADABLE, skipped ({e})", flush=True); continue
            if not names: problems.append(f"mode {m} fault {f}: no completed runs"); print(f"  fault {f:2d}: no completed runs, skipped", flush=True); continue
            X, ids, short, broken, h = [], [], 0, [], h5py.File(R, "r")

            def read(h, r):
                d = h[f"{base}/Mode{m}_IDVInfo_{f}_{size}/{r}/processdata"]
                if d.shape[0] < a.samples: return None
                x = d[:a.samples].astype(np.float32)
                if not good(x): raise ValueError("implausible values")
                return x
            for r in names:
                if len(X) == a.runs: break
                try: x = read(h, r)
                except BAD:
                    try: h.close()
                    except BAD: pass
                    R.cache.clear()
                    try: x = persistent(R, lambda q: read(q, r))
                    except BAD: broken.append(r); x = "broken"
                    h = h5py.File(R, "r")
                if x is None: short += 1
                elif not isinstance(x, str): X.append(x); ids.append(int(r[3:]))
            h.close()
            if broken: problems.append(f"mode {m} fault {f}: unreadable {broken}")
            if not X: problems.append(f"mode {m} fault {f}: nothing usable"); print(f"  fault {f:2d}: nothing usable, skipped", flush=True); continue
            X = np.stack(X); np.savez(out + ".tmp.npz", X=X, runs=ids, fault_size=size, mode=m, fault=f, onset=600); os.replace(out + ".tmp.npz", out)
            print(f"  fault {f:2d}: size {size}%  X {X.shape}  short {short}  unreadable {len(broken)}  {(R.fetched-b0)/1e6:.0f} MB in {time.time()-t:.0f} s", flush=True)
    print("\nPROBLEMS: " + ("; ".join(problems) or "none"))
    tot = sum(e.stat().st_size for e in os.scandir(a.out)); print(f"DONE. {len(os.listdir(a.out))} files, {tot/1e9:.2f} GB in {a.out}")


if __name__ == "__main__":
    main()
