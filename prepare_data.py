#!/usr/bin/env python3
"""Index MiNet v2, audit exact duplicates, generate deterministic file-level split.

IMPORTANT: Newly generated splits are NOT asserted to match the historical
train/validation/test assignments behind the published accuracy values.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, random, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, UnidentifiedImageError

EXPECTED = {
    "biotite": (749,161,160), "bornite": (293,62,63),
    "chrysocolla": (377,81,81), "malachite": (699,150,149),
    "muscovite": (241,51,52), "pyrite": (760,163,163),
    "quartz": (829,178,178),
}
EXTS = {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}
SEED_DEFAULT = 42  # NEWLY CHOSEN REPRODUCIBILITY SEED; not the historical seed.

def sha256_file(path: Path, block=1<<20):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(block),b''):h.update(chunk)
    return h.hexdigest()

def index_dataset(root: Path):
    root=root.expanduser().resolve()
    if not root.is_dir():raise FileNotFoundError(f'Dataset directory not found: {root}')
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTS)
    if not files:raise ValueError('No images found. Expected a dataset/class_name/*.jpg tree.')
    rows=[]; invalid=[]
    for p in files:
        # class determined by immediate parent; nested subdirs supported if parent not class
        ancestors=[a.name.lower().replace(' ','').replace('_','') for a in p.parents if a != root]
        label=next((cls for cls in EXPECTED if cls in ancestors),None)
        if label is None:
            invalid.append({'path':str(p.relative_to(root)),'reason':'unknown class folder'});continue
        try:
            with Image.open(p) as im:im.verify()
        except (OSError,ValueError,UnidentifiedImageError) as e:
            invalid.append({'path':str(p.relative_to(root)),'reason':str(e)});continue
        rows.append({'relative_path':p.relative_to(root).as_posix(),'class':label,'sha256':sha256_file(p)})
    return rows,invalid

def manifest(rows,seed,exact_counts):
    grouped=defaultdict(list)
    for r in rows:grouped[r['class']].append(r)
    out=[]
    for i,cls in enumerate(EXPECTED):
        records=sorted(grouped[cls],key=lambda x:x['relative_path'].casefold())
        n=len(records)
        if n==0:raise ValueError(f'Missing class: {cls}')
        if exact_counts:
            counts=EXPECTED[cls]
            if n!=sum(counts):raise ValueError(f'Class {cls}: expected {sum(counts)} files, observed {n}. Use --fractional for noncanonical copy.')
        else:
            # stratified split approximately 70/15/15 on data in folder
            nt=int(round(n*.15));nv=int(round(n*.15));counts=(n-nv-nt,nv,nt)
        # Stable per-class random generator, independent of os path iteration
        rng=random.Random(int(seed)+1009*i)
        rng.shuffle(records)
        for r,split in zip(records,['train']*counts[0]+['val']*counts[1]+['test']*counts[2]):
            out.append({**r,'split':split})
    return sorted(out,key=lambda x:(x['split'],x['class'],x['relative_path']))

def audit(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['sha256']].append(r)
    repeats=[g for g in groups.values() if len(g)>1]
    cross=[g for g in repeats if len({r['class'] for r in g})>1]
    # If manifest exists, split overlap is grounded for NEW split only.
    overlap=[g for g in repeats if len({r.get('split') for r in g})>1]
    return {
        'image_files':len(rows),'unique_sha256':len(groups),
        'additional_byte_identical_files':len(rows)-len(groups),
        'duplicate_sha256_groups':len(repeats),
        'cross_class_sha256_groups':len(cross),
        'cross_split_sha256_groups_NEW_split_only':len(overlap),
        'cross_split_identical_content_WARNING':bool(overlap),
        'notes':'SHA-256 tests exact file-byte identity only; specimen-level identity and perceptual near-duplicates are NOT established.',
    }

def write_csv(path,rows,cols):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows({k:r.get(k,'') for k in cols} for r in rows)

def build(args):
    root=Path(args.data);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rows,invalid=index_dataset(root)
    split=manifest(rows,args.seed,not args.fractional)
    cols=['relative_path','class','sha256','split']
    write_csv(out/'manifest.csv',split,cols)
    write_csv(out/'test_manifest.csv',[r for r in split if r['split']=='test'],cols)
    with (out/'test_files.txt').open('w',encoding='utf-8') as f:
        for r in split:
            if r['split']=='test':f.write(r['relative_path']+'\n')
    counts={sp:dict(Counter(r['class'] for r in split if r['split']==sp)) for sp in ('train','val','test')}
    a=audit(split)
    meta={
        'schema':'deepgeo_repro_manifest_v1',
        'generated_at_utc':datetime.now(timezone.utc).isoformat(),
        'seed':int(args.seed),
        'seed_provenance':'NEW seed set by THIS reference implementation; original historical seed is unavailable',
        'split_provenance':'NEW deterministic file-level split; NOT historical split used for manuscript results',
        'stratification':'class-specific counts, individual files; no duplicate/specimen grouping',
        'source_dataset_root':str(root.resolve()),'counts':counts,'audit':a,'invalid_files':invalid,
    }
    (out/'run_provenance.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'output':str(out.resolve()),'seed':args.seed,'counts':counts,'audit':a,'invalid_count':len(invalid)},indent=2))
    if a['cross_split_identical_content_WARNING']:
        print('WARNING: NEW split has exact duplicates across partitions; NOT specimen-independent.',file=sys.stderr)

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,help='Unzipped Kaggle data root; class directories may be nested')
    p.add_argument('--out',default='outputs/split')
    p.add_argument('--seed',type=int,default=SEED_DEFAULT)
    p.add_argument('--fractional',action='store_true',help='Use approximate proportions on subsets with noncanonical class counts')
    args=p.parse_args();build(args)
if __name__=='__main__':cli()
