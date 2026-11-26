"""
SICKLE -> small plot-level tables, run on your own computer (no unzipping, no GPU).

Reads the SICKLE zip file(s) directly (or an already-extracted folder) and writes two small files:
    sickle_obs.csv.gz      one row per (sample, satellite, date): plot-median of every band
    sickle_samples.csv     the SICKLE tabular file + crop code and pixel count per sample
Upload only these two files to Kaggle as a private dataset (a few MB instead of 5+ GB).

Usage (from a terminal / Anaconda Prompt):
    pip install numpy pandas rasterio opencv-python-headless
    python sickle_extract.py  PATH_TO_sickle.zip  [more zips or a folder ...]  --out sickle_features
Optional:
    --debug            explain step by step what happens with the first sample (use this if nothing is extracted)
    --workers 2        parallel processes (default: 3; use 1-2 on a laptop with 8 GB RAM)
    --limit 50         only process the first 50 samples (quick test)
"""
import os
# One maths thread per process: several workers each opening many OpenBLAS threads can exhaust RAM
# ("OpenBLAS error: memory allocation still failed").
for _v in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import argparse
import io
import json
import os
import re
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date

import numpy as np
import pandas as pd

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
S1_BANDS = ["VV", "VH"]
MAX_ZERO_FRAC = 0.25          # same rule as the official SICKLE loader
MASK_RES = "10m"
SCL_BAD = [0, 1, 3, 8, 9, 10]   # no data, saturated, cloud shadow, cloud medium/high, thin cirrus
MON = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
DATE_RE = re.compile(r"(20\d{2})(\d{2})(\d{2})")
CSV_NAME = "sickle_dataset_tabular.csv"
MASK_RE = re.compile(r"masks/" + MASK_RES + r"/(\d+)\.tif$")
IMG_RE = re.compile(r"images/(S1|S2)/npy/(\d+)/[^/]+\.npz$")


# ---------------------------------------------------------------- file index
def relevant(name):
    return name.endswith(CSV_NAME) or bool(MASK_RE.search(name)) or bool(IMG_RE.search(name))


class Source:
    """Uniform access to members of several zips and/or folders."""

    def __init__(self, paths):
        self.paths = paths
        self.index = {}                       # normalised member path -> (container, inner name)
        for p in paths:
            if os.path.isdir(p):
                for root, _, files in os.walk(p):
                    for f in files:
                        full = os.path.join(root, f)
                        key = full.replace("\\", "/")
                        if relevant(key):
                            self.index[key] = ("dir", full)
            else:
                with zipfile.ZipFile(p) as z:
                    for n in z.namelist():
                        if relevant(n):
                            self.index[f"{p}::{n}"] = (p, n)
        self._zips = {}

    def open_bytes(self, key):
        kind, name = self.index[key]
        if kind == "dir":
            with open(name, "rb") as f:
                return f.read()
        if kind not in self._zips:
            self._zips[kind] = zipfile.ZipFile(kind)
        return self._zips[kind].read(name)


def file_date(name, sat):
    b = os.path.basename(name)
    try:
        if sat == "S2":
            s = b.split("_")[1][:8] if b[0] == "T" else b.split("_")[0][:8]
        else:
            s = b.split("_")[4][:8]
        return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    except Exception:
        m = DATE_RE.search(b)
        return date(*map(int, m.groups())) if m else None


# ---------------------------------------------------------------- worker
_ZIPS = {}


def read_member(ref):
    kind, name = ref
    if kind == "dir":
        with open(name, "rb") as f:
            return f.read()
    if kind not in _ZIPS:
        _ZIPS[kind] = zipfile.ZipFile(kind)
    return _ZIPS[kind].read(name)


def process(task, debug=False):
    import cv2
    import rasterio
    cv2.setNumThreads(0)
    from rasterio.io import MemoryFile

    uid, plot, season, year, mask_ref, img_refs = task
    out = dict(UNIQUE_ID=uid, crop_code=-1, n_pixels=0, obs=[], error="", n_files=len(img_refs),
               skip_date=0, skip_window=0, skip_zero=0, skip_cloud=0, skip_read=0)
    log = print if debug else (lambda *x, **k: None)
    try:
        start = date(int(year), MON[season.split("-")[0].strip().lower()[:3]], 1)
        with MemoryFile(read_member(mask_ref)) as mf, mf.open() as ds:
            mask = ds.read()
            m_transform, m_crs = ds.transform, ds.crs
        plot_px = np.rint(np.nan_to_num(mask[0])).astype(np.int64) == plot
        log(f"UID {uid} | PLOT_ID {plot} | season {season} {year} -> start {start}")
        log(f"mask shape {mask.shape}; plot ids in mask: {np.unique(mask[0])[:15]}; crop codes: {np.unique(mask[1])[:15]}")
        log(f"pixels of this plot: {int(plot_px.sum())}; image files: {len(img_refs)}; mask CRS: {m_crs}")
        out["n_pixels"] = int(plot_px.sum())
        codes = mask[1][plot_px]
        codes = np.rint(codes[np.isfinite(codes) & (codes > 0)]).astype(np.int64)
        out["crop_code"] = int(np.bincount(codes).argmax()) if codes.size else -1
        if not plot_px.any():
            return out
        try:  # plot outline in lon/lat, for Earth Engine (AlphaEarth) extraction
            from rasterio.features import shapes
            from rasterio.warp import transform_geom
            import json as _json
            polys = [g for g, v in shapes(plot_px.astype(np.uint8), mask=plot_px, transform=m_transform) if v == 1]
            if polys and m_crs is not None:
                geom = {"type": "MultiPolygon", "coordinates": [p["coordinates"] for p in polys]}
                g84 = transform_geom(m_crs, "EPSG:4326", geom)
                out["geometry"] = _json.dumps(g84)
                xs = [c[0] for poly in g84["coordinates"] for ring in poly for c in ring]
                ys = [c[1] for poly in g84["coordinates"] for ring in poly for c in ring]
                out["LONGITUDE"], out["LATITUDE"] = float(np.mean(xs)), float(np.mean(ys))
        except Exception as e:
            out["geom_error"] = repr(e)
        seen = {"S1": 0, "S2": 0}
        for sat, ref in img_refs:
            bands = S2_BANDS if sat == "S2" else S1_BANDS
            seen[sat] += 1
            show = debug and seen[sat] <= 4
            d = file_date(ref[1], sat)
            if d is None:
                out["skip_date"] += 1
                if show: log(f"  {sat} {os.path.basename(ref[1])}: could not read a date")
                continue
            day = (d - start).days
            if not 0 <= day <= 183:
                out["skip_window"] += 1
                if show: log(f"  {sat} {os.path.basename(ref[1])}: date {d}, day {day} outside 0-183")
                continue
            try:
                z = np.load(io.BytesIO(read_member(ref)))
                if show:
                    log(f"  {sat} {os.path.basename(ref[1])}: date {d}, day {day}, keys {list(z.keys())}, "
                        f"shape {z[list(z.keys())[0]].shape}")
                use_px = plot_px
                if sat == "S2" and "SCL" in z.files:
                    scl = z["SCL"]
                    if scl.shape != plot_px.shape:
                        scl = cv2.resize(scl.astype(np.float32), plot_px.shape[::-1], interpolation=cv2.INTER_NEAREST)
                    clear = ~np.isin(np.rint(scl).astype(np.int64), SCL_BAD)
                    if clear[plot_px].mean() < 1 - MAX_ZERO_FRAC:
                        out["skip_cloud"] += 1
                        if show: log(f"    -> skipped: SCL marks {1-clear[plot_px].mean():.0%} of the plot as cloud/shadow")
                        continue
                    use_px = plot_px & clear
                vals = []
                for b in bands:
                    a = z[b].astype(np.float32)
                    if a.shape != plot_px.shape:
                        a = cv2.resize(a, plot_px.shape[::-1], interpolation=cv2.INTER_NEAREST)
                    p = a[use_px]
                    if b == bands[0] and np.mean((a[plot_px] == 0) | ~np.isfinite(a[plot_px])) > MAX_ZERO_FRAC:
                        vals = None
                        out["skip_zero"] += 1
                        if show: log(f"    -> skipped: more than 25% zero pixels in the plot")
                        break
                    p = p[(p != 0) & np.isfinite(p)]
                    vals.append(float(np.median(p)) if p.size else np.nan)
                if vals is not None:
                    out["obs"].append((sat, day, vals))
                    if show: log(f"    -> kept: {dict(zip(bands, np.round(vals, 3)))}")
            except Exception as e:
                out["skip_read"] += 1
                if show or (debug and out["skip_read"] <= 3):
                    log(f"  {sat} {os.path.basename(ref[1])}: READ ERROR {e!r}")
                continue
    except Exception as e:
        out["error"] = repr(e)
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="SICKLE zip file(s) and/or extracted folder(s)")
    ap.add_argument("--out", default="sickle_features")
    ap.add_argument("--workers", type=int, default=min(3, max(1, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--debug", action="store_true", help="explain in detail what happens with the first sample, then stop")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    t0 = time.time()
    print("Indexing", a.inputs, "...")
    src = Source(a.inputs)
    csv_keys = [k for k in src.index if k.endswith(CSV_NAME)]
    if not csv_keys:
        sys.exit(f"{CSV_NAME} not found in the inputs.")
    csv_keys.sort(key=len)
    df = pd.read_csv(io.BytesIO(src.open_bytes(csv_keys[0])))
    print(f"Found {len(df)} samples in {csv_keys[0]} ({len(src.index)} files indexed, {time.time()-t0:.0f}s)")

    masks, imgs = {}, defaultdict(list)
    for k in src.index:
        m = MASK_RE.search(k)
        if m:
            masks[int(m.group(1))] = k
            continue
        m = IMG_RE.search(k)
        if m:
            imgs[int(m.group(2))].append((m.group(1), k))
    print(f"masks: {len(masks)} | samples with S1/S2 images: {len(imgs)}")

    tasks = []
    for r in df.itertuples(index=False):
        uid = int(r.UNIQUE_ID)
        if uid in masks:
            refs = [(sat, src.index[k]) for sat, k in sorted(imgs.get(uid, []))]
            tasks.append((uid, int(r.PLOT_ID), str(r.STANDARD_SEASON), int(r.YEAR), src.index[masks[uid]], refs))
    if a.debug:
        r = process(tasks[0], debug=True)
        print("\nSUMMARY", {k: v for k, v in r.items() if k != "obs"}, "| kept observations:", len(r["obs"]))
        return
    if a.limit:
        tasks = tasks[: a.limit]
    print(f"Processing {len(tasks)} samples with {a.workers} workers ...")

    results, done = [], 0
    del src  # free the file list before starting workers
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process, t) for t in tasks]
        for f in as_completed(futs):
            results.append(f.result())
            done += 1
            if done % 50 == 0 or done == len(tasks):
                el = time.time() - t0
                print(f"  {done}/{len(tasks)}  elapsed {el/60:.1f} min  eta {el/done*(len(tasks)-done)/60:.1f} min", flush=True)

    rows = []
    for r in results:
        for sat, day, vals in r["obs"]:
            bands = S2_BANDS if sat == "S2" else S1_BANDS
            rows.append(dict(UNIQUE_ID=r["UNIQUE_ID"], sat=sat, day=day, **dict(zip(bands, vals))))
    cols = ["UNIQUE_ID", "sat", "day"] + S2_BANDS + S1_BANDS
    obs = pd.DataFrame(rows, columns=cols).sort_values(["UNIQUE_ID", "sat", "day"])
    keys = ["UNIQUE_ID", "crop_code", "n_pixels", "n_files", "skip_date", "skip_window", "skip_zero", "skip_cloud", "skip_read", "error",
            "LONGITUDE", "LATITUDE", "geometry"]
    meta = pd.DataFrame([{k: r.get(k) for k in keys} for r in results])
    lat = meta.LATITUDE.dropna()
    if len(lat) and abs(lat.median()) > 1:      # real coordinates (SICKLE's public masks have none: origin at 0,0)
        geo = meta.dropna(subset=["geometry"])
        with open(os.path.join(a.out, "sickle_plots.geojson"), "w") as f:
            json.dump({"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {"UNIQUE_ID": int(u), "crop_code": int(c)}, "geometry": json.loads(g)}
                for u, c, g in zip(geo.UNIQUE_ID, geo.crop_code, geo.geometry)]}, f)
        print(f"plot outlines written for {len(geo)} samples (sickle_plots.geojson)")
    else:
        print("Note: the masks carry no real location (origin 0,0), so no plot outlines/coordinates were written.")
        meta = meta.drop(columns=["LONGITUDE", "LATITUDE"])
    meta = meta.drop(columns=["geometry"])
    print("\nFiles skipped, summed over samples:", meta[["n_files", "skip_date", "skip_window", "skip_zero", "skip_cloud", "skip_read"]].sum().to_dict())
    if obs.empty:
        print("WARNING: no observations were kept. Run again with --debug to see where the extraction stops.")
    dup = [c for c in ["LONGITUDE", "LATITUDE"] if c in df.columns]
    samples = df.merge(meta, on="UNIQUE_ID", how="left", suffixes=("", "_plot"))

    obs.to_csv(os.path.join(a.out, "sickle_obs.csv.gz"), index=False)
    samples.to_csv(os.path.join(a.out, "sickle_samples.csv"), index=False)
    n_err = (samples.error.fillna("") != "").sum()
    print(f"\nDone in {(time.time()-t0)/60:.1f} min. {len(obs)} observations, {n_err} samples with errors.")
    print("Upload this folder to Kaggle as a private dataset:", os.path.abspath(a.out))
    for f in os.listdir(a.out):
        print(f"  {f}: {os.path.getsize(os.path.join(a.out, f))/1e6:.1f} MB")


if __name__ == "__main__":
    main()
