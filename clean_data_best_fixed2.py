#!/usr/bin/env python3
"""
Clean and split chest X-ray datasets for 3-class classification:
COVID / Normal / Pneumonia

What this script does
---------------------
1) Scans one or more dataset roots.
2) Maps source folders into 3 target classes.
3) Skips masks / non-Xray / broken images.
4) Detects exact duplicates using normalized pixel MD5.
5) Detects near-duplicates using dHash + Hamming distance.
6) Flags cross-label duplicate conflicts for manual review.
7) Exports a clean manifest CSV.
8) Creates train/val/test splits.
   - Uses greedy stratified group split if a group key is available.
   - Falls back to stratified sample split otherwise.
9) Materializes split folders by copying or linking files.

Recommended use
---------------
- Balance ONLY the train set later during training.
- Keep val/test natural.
- Use patient_id as group if you have it.
- If you do not have patient_id, this script falls back to source-based grouping heuristics.

Example
-------
python clean_data_best.py \
  --inputs "/mnt/d/cv/COVID19_Pneumonia_Normal_Chest_Xray_PA_Dataset" \
           "/mnt/d/cv/COVID-19_Radiography_Dataset" \
  --out "/mnt/d/cv/cxr_project/clean_v3" \
  --train-frac 0.70 --val-frac 0.15 --test-frac 0.15 \
  --near-dup-thresh 6 \
  --materialize copy

Optional metadata CSV columns
-----------------------------
If you have a metadata CSV, pass --metadata-csv. Supported columns:
- path or rel_path       : file path to match against scanned file
- patient_id             : patient / subject identifier
- source_id              : acquisition source or dataset id

The script will use patient_id first for grouping, then source_id.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    from sklearn.model_selection import StratifiedShuffleSplit
except Exception:
    StratifiedShuffleSplit = None

VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MASK_HINTS = {
    "mask",
    "masks",
    "lung_mask",
    "lung masks",
    "segmentation",
    "segment",
    "label",
    "labels",
    "gt",
    "annotation",
    "annotations",
}

# ---------- class mapping heuristics ----------

def infer_target_class(path: Path) -> Optional[str]:
    """Map source folder/file names into target classes safely.

    Priority:
    1) nearest class-like folder names
    2) filename stem fallback only

    Returns one of: covid, normal, pneumonia, or None if not a usable class.
    """
    s_full = str(path).replace("\\", "/").lower()

    # Exclude masks and known non-image folders early.
    if any(f"/{hint}/" in s_full or s_full.endswith(f"/{hint}") for hint in MASK_HINTS):
        return None

    # 1) Prefer folder names near the file, not the whole absolute path.
    parts = [p.lower() for p in path.parts]
    for p in reversed(parts):
        if p == "normal":
            return "normal"
        if p in {"viral pneumonia", "viral_pneumonia", "lung opacity", "lung_opacity", "pneumonia"}:
            return "pneumonia"
        if p in {"covid", "covid-19", "covid19"}:
            return "covid"

    # 2) Fallback: use filename stem only.
    stem = path.stem.lower()
    if "viral pneumonia" in stem or "viral_pneumonia" in stem:
        return "pneumonia"
    if "lung opacity" in stem or "lung_opacity" in stem:
        return "pneumonia"
    if re.search(r"(^|[_\-])normal([_\-]|$)", stem):
        return "normal"
    if re.search(r"(^|[_\-])pneumonia([_\-]|$)", stem):
        return "pneumonia"
    if re.search(r"(^|[_\-])covid([_\-]|$)", stem) or "covid19" in stem or "covid-19" in stem:
        return "covid"

    return None


def looks_like_mask(path: Path) -> bool:
    s = str(path).replace("\\", "/").lower()
    stem = path.stem.lower()
    return any(h in s for h in MASK_HINTS) or stem.endswith("_mask") or stem.endswith("-mask")


# ---------- metadata / grouping ----------

def load_metadata(metadata_csv: Optional[str]) -> Dict[str, Dict[str, str]]:
    if not metadata_csv:
        return {}
    df = pd.read_csv(metadata_csv)
    cols = {c.lower(): c for c in df.columns}
    path_col = cols.get("path") or cols.get("rel_path")
    if not path_col:
        raise ValueError("metadata CSV must contain 'path' or 'rel_path' column")

    patient_col = cols.get("patient_id")
    source_col = cols.get("source_id")
    if not patient_col and not source_col:
        raise ValueError("metadata CSV should contain at least 'patient_id' or 'source_id'")

    out = {}
    for _, row in df.iterrows():
        key = str(row[path_col]).replace("\\", "/")
        rec = {}
        if patient_col and pd.notna(row[patient_col]):
            rec["patient_id"] = str(row[patient_col])
        if source_col and pd.notna(row[source_col]):
            rec["source_id"] = str(row[source_col])
        out[key] = rec
    return out


def extract_patient_like_token(path: Path) -> Optional[str]:
    """Best-effort heuristic when explicit metadata is absent.

    This is intentionally conservative: only returns a group if it sees a clear patient-like token.
    """
    txt = path.stem.lower()
    patterns = [
        r"(?:patient|subject|case|person|pt|pid|id)[_\- ]?([a-z0-9]+)",
        r"^([a-z]{1,4}\d{3,})$",
        r"^([a-z]*\d{5,})",
    ]
    for pat in patterns:
        m = re.search(pat, txt)
        if m:
            return m.group(1)
    return None


# ---------- image hashing ----------

def open_rgb(path: Path) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def normalized_pixel_md5(img: Image.Image) -> str:
    arr = np.asarray(img, dtype=np.uint8)
    return hashlib.md5(arr.tobytes()).hexdigest()


def dhash_hex(img: Image.Image, hash_size: int = 16) -> str:
    g = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    width = math.ceil(len(bits) / 4)
    return f"{value:0{width}x}"


def hamming_hex(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


# ---------- data model ----------
@dataclass
class Record:
    abs_path: str
    rel_path: str
    dataset_name: str
    source_tag: str
    source_id: str
    original_class: str
    target_class: str
    patient_id: str
    group_key: str
    width: int
    height: int
    pixel_md5: str
    dhash: str
    keep: bool = True
    status: str = "ok"
    reason: str = ""
    split: str = ""
    final_name: str = ""


# ---------- scan ----------
def choose_source_tag(path: Path, root: Path) -> str:
    rel_parts = path.relative_to(root).parts
    if not rel_parts:
        return root.name
    # Prefer top folder under root for source tag.
    return f"{root.name}:{rel_parts[0]}"


def scan_inputs(inputs: Sequence[str], metadata_csv: Optional[str], min_size: int) -> pd.DataFrame:
    metadata = load_metadata(metadata_csv)
    records: List[Record] = []
    skipped = Counter()

    for root_str in inputs:
        root = Path(root_str).expanduser().resolve()
        if not root.exists():
            print(f"[WARN] input not found: {root}", file=sys.stderr)
            continue

        files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS]
        print(f"[INFO] scanning {root} -> {len(files)} candidate image files")

        for path in files:
            if looks_like_mask(path):
                skipped["mask_or_label_file"] += 1
                continue

            target_class = infer_target_class(path)
            if target_class is None:
                skipped["unmapped_or_non_target_class"] += 1
                continue

            rel_path = path.relative_to(root).as_posix()
            meta = metadata.get(rel_path) or metadata.get(path.as_posix()) or {}

            try:
                img = open_rgb(path)
                w, h = img.size
                if min(w, h) < min_size:
                    skipped["too_small"] += 1
                    continue
                md5 = normalized_pixel_md5(img)
                d_hash = dhash_hex(img)
            except (UnidentifiedImageError, OSError, ValueError) as e:
                skipped[f"broken_image:{type(e).__name__}"] += 1
                continue

            patient_id = str(meta.get("patient_id") or "").strip()
            source_id = str(meta.get("source_id") or choose_source_tag(path, root))
            group_key = patient_id if patient_id else f"src::{source_id}"

            # original class = nearest class-like folder if possible.
            lower_parts = [p.lower() for p in path.parts]
            original_class = next(
                (
                    p
                    for p in reversed(lower_parts)
                    if p in {"covid", "covid-19", "covid19", "normal", "pneumonia", "viral pneumonia", "viral_pneumonia", "lung opacity", "lung_opacity"}
                ),
                "unknown",
            )

            records.append(
                Record(
                    abs_path=str(path),
                    rel_path=rel_path,
                    dataset_name=root.name,
                    source_tag=choose_source_tag(path, root),
                    source_id=source_id,
                    original_class=original_class,
                    target_class=target_class,
                    patient_id=patient_id,
                    group_key=group_key,
                    width=w,
                    height=h,
                    pixel_md5=md5,
                    dhash=d_hash,
                )
            )

    print("[INFO] skipped summary:")
    for k, v in skipped.most_common():
        print(f"  - {k}: {v}")

    if not records:
        raise RuntimeError("No usable images found after scanning.")

    df = pd.DataFrame([asdict(r) for r in records])
    return df


# ---------- exact duplicates ----------
def mark_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    groups = df.groupby("pixel_md5").indices
    for _, idxs in groups.items():
        idxs = list(idxs)
        if len(idxs) == 1:
            continue

        sub = df.loc[idxs].copy()
        label_count = sub["target_class"].nunique()
        # Keep highest resolution one if same label. If conflicting labels, mark all for review.
        if label_count > 1:
            df.loc[idxs, "keep"] = False
            df.loc[idxs, "status"] = "review"
            df.loc[idxs, "reason"] = "exact_duplicate_label_conflict"
            continue

        sub["area"] = sub["width"] * sub["height"]
        keep_idx = sub.sort_values(["area", "abs_path"], ascending=[False, True]).index[0]
        drop_idxs = [i for i in idxs if i != keep_idx]
        df.loc[drop_idxs, "keep"] = False
        df.loc[drop_idxs, "status"] = "removed"
        df.loc[drop_idxs, "reason"] = "exact_duplicate"
    return df


# ---------- near duplicates ----------
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def mark_near_duplicates(df: pd.DataFrame, near_dup_thresh: int = 6) -> pd.DataFrame:
    df = df.copy()
    keepable = df[df["keep"]].reset_index()  # preserve original index in 'index'
    n = len(keepable)
    if n == 0:
        return df

    uf = UnionFind(n)

    # Multi-bucket candidate generation to avoid O(N^2).
    buckets = defaultdict(list)
    for i, row in keepable.iterrows():
        h = row["dhash"]
        for prefix_len in (8, 12, 16):
            buckets[(prefix_len, h[:prefix_len])].append(i)

    checked = set()
    for cand_idxs in buckets.values():
        if len(cand_idxs) < 2:
            continue
        cand_idxs = sorted(set(cand_idxs))
        for i_pos in range(len(cand_idxs)):
            i = cand_idxs[i_pos]
            hi = keepable.at[i, "dhash"]
            for j_pos in range(i_pos + 1, len(cand_idxs)):
                j = cand_idxs[j_pos]
                pair = (i, j)
                if pair in checked:
                    continue
                checked.add(pair)
                hj = keepable.at[j, "dhash"]
                if hamming_hex(hi, hj) <= near_dup_thresh:
                    uf.union(i, j)

    clusters = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    for member_idxs in clusters.values():
        if len(member_idxs) == 1:
            continue

        sub = keepable.loc[member_idxs].copy()
        orig_df_idxs = sub["index"].tolist()
        label_count = sub["target_class"].nunique()

        if label_count > 1:
            df.loc[orig_df_idxs, "keep"] = False
            df.loc[orig_df_idxs, "status"] = "review"
            df.loc[orig_df_idxs, "reason"] = "near_duplicate_label_conflict"
            continue

        # Same label -> keep best resolution, prefer non-review/ok, stable path tie-break.
        sub["area"] = sub["width"] * sub["height"]
        keep_df_idx = sub.sort_values(["area", "abs_path"], ascending=[False, True])["index"].iloc[0]
        drop_df_idxs = [x for x in orig_df_idxs if x != keep_df_idx]
        df.loc[drop_df_idxs, "keep"] = False
        df.loc[drop_df_idxs, "status"] = "removed"
        df.loc[drop_df_idxs, "reason"] = "near_duplicate"

    return df


# ---------- split ----------
def greedy_group_stratified_split(
    df: pd.DataFrame,
    target_fracs: Tuple[float, float, float],
    seed: int,
) -> pd.Series:
    """Greedy approximate stratified group split.

    Expects columns: group_key, target_class
    Returns a Series of split labels aligned with df index.
    """
    rng = random.Random(seed)
    splits = ["train", "val", "test"]
    frac_map = dict(zip(splits, target_fracs))

    groups = (
        df.groupby(["group_key", "target_class"]).size().unstack(fill_value=0)
        .reindex(columns=sorted(df["target_class"].unique()), fill_value=0)
    )
    groups["__total__"] = groups.sum(axis=1)

    total_counts = groups.drop(columns=["__total__"]).sum(axis=0).to_dict()
    total_n = int(groups["__total__"].sum())

    group_rows = list(groups.iterrows())
    rng.shuffle(group_rows)
    # Larger / more imbalanced groups first.
    def priority(item):
        _, row = item
        counts = row.drop(labels=["__total__"]).to_numpy(dtype=float)
        return (row["__total__"], counts.std())

    group_rows.sort(key=priority, reverse=True)

    cur_counts = {sp: Counter() for sp in splits}
    cur_n = {sp: 0 for sp in splits}
    assignment = {}

    class_names = [c for c in groups.columns if c != "__total__"]

    for group_key, row in group_rows:
        best_split = None
        best_score = None
        row_counts = {c: int(row[c]) for c in class_names}
        row_n = int(row["__total__"])

        for sp in splits:
            tmp_n = {k: cur_n[k] for k in splits}
            tmp_counts = {k: Counter(cur_counts[k]) for k in splits}
            tmp_n[sp] += row_n
            tmp_counts[sp].update(row_counts)

            # Objective: overall size + per-class proportion error.
            size_err = 0.0
            class_err = 0.0
            for s in splits:
                target_n = frac_map[s] * total_n
                size_err += ((tmp_n[s] - target_n) / max(1.0, target_n)) ** 2
                for c in class_names:
                    target_c = frac_map[s] * total_counts[c]
                    class_err += ((tmp_counts[s][c] - target_c) / max(1.0, target_c)) ** 2

            score = size_err + 2.0 * class_err
            if best_score is None or score < best_score:
                best_score = score
                best_split = sp

        assignment[group_key] = best_split
        cur_n[best_split] += row_n
        cur_counts[best_split].update(row_counts)

    return df["group_key"].map(assignment)



def stratified_sample_split(df: pd.DataFrame, target_fracs: Tuple[float, float, float], seed: int) -> pd.Series:
    if StratifiedShuffleSplit is None:
        raise RuntimeError("scikit-learn is required for fallback stratified split.")

    train_frac, val_frac, test_frac = target_fracs
    y = df["target_class"].to_numpy()
    idx = np.arange(len(df))

    # First split train vs temp.
    sss1 = StratifiedShuffleSplit(n_splits=1, train_size=train_frac, random_state=seed)
    train_idx, temp_idx = next(sss1.split(idx, y))

    temp_df = df.iloc[temp_idx].copy()
    temp_y = temp_df["target_class"].to_numpy()
    val_rel = val_frac / (val_frac + test_frac)

    sss2 = StratifiedShuffleSplit(n_splits=1, train_size=val_rel, random_state=seed)
    val_rel_idx, test_rel_idx = next(sss2.split(np.arange(len(temp_df)), temp_y))
    val_idx = temp_df.index[val_rel_idx]
    test_idx = temp_df.index[test_rel_idx]

    split = pd.Series(index=df.index, dtype=object)
    split.iloc[train_idx] = "train"
    split.loc[val_idx] = "val"
    split.loc[test_idx] = "test"
    return split


# ---------- materialize ----------
def safe_copy_or_link(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "symlink":
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unsupported materialize mode: {mode}")


# ---------- reports ----------
def save_reports(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "manifest_all.csv", index=False)
    df[df["keep"]].to_csv(out_dir / "manifest_keep.csv", index=False)
    df[(~df["keep"]) & (df["status"] == "review")].to_csv(out_dir / "manifest_review.csv", index=False)
    df[(~df["keep"]) & (df["status"] == "removed")].to_csv(out_dir / "manifest_removed.csv", index=False)

    summary = {
        "total_scanned_kept_or_flagged": int(len(df)),
        "usable_after_cleaning": int(df["keep"].sum()),
        "removed": int(((~df["keep"]) & (df["status"] == "removed")).sum()),
        "review": int(((~df["keep"]) & (df["status"] == "review")).sum()),
        "counts_all_target_class": df["target_class"].value_counts().sort_index().to_dict(),
        "counts_keep_target_class": df[df["keep"]]["target_class"].value_counts().sort_index().to_dict(),
        "reason_counts": df["reason"].value_counts().to_dict(),
    }

    if "split" in df.columns and df["split"].notna().any():
        split_counts = (
            df[df["keep"]]
            .groupby(["split", "target_class"]).size().unstack(fill_value=0)
            .sort_index()
            .to_dict(orient="index")
        )
        summary["split_counts"] = split_counts

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Human-readable text summary.
    with open(out_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write("CLEAN DATA SUMMARY\n")
        f.write("==================\n")
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")


# ---------- main ----------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Clean and split chest X-ray datasets for 3-class classification")
    ap.add_argument("--inputs", nargs="+", required=True, help="One or more dataset roots")
    ap.add_argument("--out", required=True, help="Output root directory")
    ap.add_argument("--metadata-csv", default=None, help="Optional metadata CSV with patient_id/source_id")
    ap.add_argument("--min-size", type=int, default=128, help="Minimum allowed image side length")
    ap.add_argument("--near-dup-thresh", type=int, default=6, help="dHash Hamming threshold for near-duplicates")
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--materialize", choices=["copy", "hardlink", "symlink", "none"], default="copy")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    total = args.train_frac + args.val_frac + args.test_frac
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train/val/test fractions must sum to 1.0")

    out_dir = Path(args.out).expanduser().resolve()
    report_dir = out_dir / "reports"
    split_dir = out_dir / "splits"
    report_dir.mkdir(parents=True, exist_ok=True)

    print("[STEP 1/5] scanning inputs...")
    df = scan_inputs(args.inputs, args.metadata_csv, args.min_size)
    save_reports(df, report_dir / "01_scan")

    print("[STEP 2/5] marking exact duplicates...")
    df = mark_exact_duplicates(df)
    save_reports(df, report_dir / "02_exact_dup")

    print("[STEP 3/5] marking near-duplicates...")
    df = mark_near_duplicates(df, near_dup_thresh=args.near_dup_thresh)
    save_reports(df, report_dir / "03_near_dup")

    print("[STEP 4/5] splitting cleaned data...")
    clean_df = df[df["keep"]].copy()

    # Only use group split if there is evidence of grouping beyond a trivial unique-per-file fallback.
    patient_cov = clean_df["patient_id"].fillna("").astype(str).str.len().gt(0).mean()
    print(f"[INFO] patient_id coverage: {patient_cov:.1%}")
    use_group_split = patient_cov >= 0.95
    if use_group_split:
        split_series = greedy_group_stratified_split(
            clean_df,
            target_fracs=(args.train_frac, args.val_frac, args.test_frac),
            seed=args.seed,
        )
        method = "greedy_group_stratified_split"
    else:
        split_series = stratified_sample_split(
            clean_df,
            target_fracs=(args.train_frac, args.val_frac, args.test_frac),
            seed=args.seed,
        )
        method = "stratified_sample_split"

    df.loc[clean_df.index, "split"] = split_series.values
    print(f"[INFO] split method: {method}")
    save_reports(df, report_dir / "04_split")

    print("[STEP 5/5] materializing split folders...")
    if args.materialize != "none":
        name_counts = Counter()
        final_names = {}
        for idx, row in df[df["keep"]].iterrows():
            ext = Path(row["abs_path"]).suffix.lower()
            base = f"{row['dataset_name']}__{row['target_class']}__{Path(row['rel_path']).stem}"
            name_counts[base] += 1
            if name_counts[base] > 1:
                base = f"{base}__{name_counts[base]:03d}"
            fname = f"{base}{ext}"
            final_names[idx] = fname
            dst = split_dir / row["split"] / row["target_class"] / fname
            safe_copy_or_link(Path(row["abs_path"]), dst, args.materialize)
        df.loc[list(final_names.keys()), "final_name"] = pd.Series(final_names)
        save_reports(df, report_dir / "05_materialized")
    else:
        save_reports(df, report_dir / "05_materialized")

    # Friendly console summary.
    print("\n[DONE]")
    print(f"Output root: {out_dir}")
    print(f"Manifest    : {report_dir / '05_materialized' / 'manifest_all.csv'}")
    print(f"Summary     : {report_dir / '05_materialized' / 'summary.json'}")
    if args.materialize != "none":
        print(f"Split dir    : {split_dir}")

    keep_counts = df[df["keep"]]["target_class"].value_counts().sort_index().to_dict()
    print(f"Kept counts : {keep_counts}")
    if df['split'].notna().any():
        split_counts = df[df["keep"]].groupby(["split", "target_class"]).size().unstack(fill_value=0)
        print("Split counts:")
        print(split_counts)


if __name__ == "__main__":
    main()
