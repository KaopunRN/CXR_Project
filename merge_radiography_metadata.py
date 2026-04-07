#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional

import pandas as pd


def normalize_col(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(name).strip().lower())


def pick_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    norm_map = {normalize_col(c): c for c in df.columns}
    for cand in candidates:
        key = normalize_col(cand)
        if key in norm_map:
            return norm_map[key]
    return None


def infer_source_id(class_name: str) -> str:
    name = class_name.strip().lower()
    if name == 'covid':
        return 'covid19_radiography:covid'
    if name == 'normal':
        return 'covid19_radiography:normal'
    if name in {'lung_opacity', 'lung opacity'}:
        return 'covid19_radiography:lung_opacity'
    if name in {'viral pneumonia', 'viral_pneumonia'}:
        return 'covid19_radiography:viral_pneumonia'
    return f'covid19_radiography:{name.replace(" ", "_")}'


def build_rel_path(class_name: str, filename: str) -> str:
    class_folder = class_name
    image_folder = 'images'
    return f'{class_folder}/{image_folder}/{filename}'.replace('\\', '/')


def main() -> None:
    parser = argparse.ArgumentParser(description='Merge COVID-19 Radiography Dataset XLSX metadata into metadata.csv')
    parser.add_argument('--root', required=True, help='Dataset root, e.g. E:\\CXR_Project\\COVID-19_Radiography_Dataset')
    parser.add_argument('--out', default=None, help='Output CSV path (default: <root>/metadata.csv)')
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    out_csv = Path(args.out).expanduser().resolve() if args.out else root / 'metadata.csv'

    xlsx_specs = [
        ('COVID', root / 'COVID.metadata.xlsx'),
        ('Normal', root / 'Normal.metadata.xlsx'),
        ('Lung_Opacity', root / 'Lung_Opacity.metadata.xlsx'),
        ('Viral Pneumonia', root / 'Viral Pneumonia.metadata.xlsx'),
    ]

    all_rows = []

    for class_name, xlsx_path in xlsx_specs:
        if not xlsx_path.exists():
            print(f'[WARN] not found: {xlsx_path}')
            continue

        df = pd.read_excel(xlsx_path)
        print(f'\n[INFO] {xlsx_path.name}')
        print('       columns =', list(df.columns))

        file_col = pick_col(df, [
            'file_name', 'filename', 'image_name', 'imagename', 'image file', 'imagefile',
            'xray_image_name', 'xrayimagename', 'name', 'image', 'filepath', 'file path',
            'path', 'rel_path'
        ])
        patient_col = pick_col(df, [
            'patient_id', 'patientid', 'patient id', 'subject_id', 'subjectid', 'case_id',
            'caseid', 'id'
        ])
        source_col = pick_col(df, [
            'source', 'source_id', 'sourceid', 'data_source', 'dataset', 'origin'
        ])

        if file_col is None:
            raise ValueError(
                f'Cannot find filename column in {xlsx_path.name}. '\
                f'Available columns: {list(df.columns)}'
            )

        tmp = pd.DataFrame()
        tmp['filename'] = df[file_col].astype(str).str.strip()
        tmp = tmp[tmp['filename'] != '']
        tmp['rel_path'] = tmp['filename'].map(lambda x: build_rel_path(class_name, x))
        tmp['path'] = tmp['rel_path']
        tmp['patient_id'] = df[patient_col].astype(str).str.strip() if patient_col else ''
        tmp['source_id'] = df[source_col].astype(str).str.strip() if source_col else infer_source_id(class_name)
        tmp['class_folder'] = class_name
        tmp['meta_file'] = xlsx_path.name

        all_rows.append(tmp)

        print(f'       filename_col = {file_col}')
        print(f'       patient_col  = {patient_col}')
        print(f'       source_col   = {source_col}')
        print(f'       rows kept    = {len(tmp)}')

    if not all_rows:
        raise RuntimeError('No metadata rows were loaded. Check --root path and xlsx files.')

    merged = pd.concat(all_rows, ignore_index=True)
    merged = merged.drop_duplicates(subset=['rel_path'], keep='first').reset_index(drop=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)

    print('\n[OK] saved metadata CSV:', out_csv)
    print('[OK] total rows:', len(merged))
    print('[OK] columns:', list(merged.columns))
    print('\nUse this with clean_data_best.py like:')
    print(f'python clean_data_best.py --inputs "{root}" --out "{root.parent / "clean_v3_best"}" --metadata-csv "{out_csv}" --near-dup-thresh 6 --materialize copy')


if __name__ == '__main__':
    main()
