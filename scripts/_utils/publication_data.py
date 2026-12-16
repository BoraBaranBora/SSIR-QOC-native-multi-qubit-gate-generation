#!/usr/bin/env python3
"""Extract exact compact convergence arrays from verified external raw campaign.
Does not unpack all histories/checkpoints; does not launch optimizations.
Writes only a new scratch directory and a new compact convergence directory.
"""
import argparse, csv, hashlib, json, tarfile, shutil
from pathlib import Path, PurePosixPath
from .common import ROOT,DATA,GATES,sha,generator,endpoints
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--workdir',type=Path,required=True)
    p.add_argument('--out',type=Path,default=DATA/'convergence')
    p.add_argument('--extract-controls',action='store_true',help='Also extract the selected raw waveforms')
    a=p.parse_args(); work=a.workdir.resolve(); out=a.out.resolve()
    if work.exists() or out.exists():raise SystemExit('Choose new workdir and out paths; no overwrites.')
    expected={name:h for h,name in (line.split() for line in (DATA/'SHA256SUMS').read_text().splitlines())}
    original_sha = expected['raw_campaign.tar.gz']
    public_sha = 'cbece49db314369d96b5b1346cbe7e195f9f9ecba7e52667f817a740a76dd59b'
    actual_sha = sha(a.archive)
    if actual_sha not in {original_sha, public_sha}:
        raise SystemExit('Raw archive SHA256 mismatch')
    archive_kind = 'original' if actual_sha == original_sha else 'sanitized_public'
    print(f'Raw archive SHA256 verified ({archive_kind}).', flush=True)
    selected = set()
    if a.extract_controls:
        with (DATA/'selected_runs.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                folder=PurePosixPath(row['original_checkpoint']).parent
                selected.update(str(folder/name) for name in ('best_controls.npz','checkpoint_best_controls.npz'))
        assert len(selected)==20
    work.mkdir(parents=True); seen=set(); manifest=None; extracted={}; controls={}
    with tarfile.open(a.archive,'r|gz') as t:
        for m in t:
            name=m.name; rel=PurePosixPath(name)
            if not m.isfile() or rel.is_absolute() or '..' in rel.parts or '\\' in name or ':' in name or name in seen:raise ValueError(f'Unsafe/duplicate archive entry: {name}')
            seen.add(name)
            if name=='capture_manifest_sha256.json':manifest=json.load(t.extractfile(m));continue
            if name in selected:
                dest=work.joinpath(*rel.parts);dest.parent.mkdir(parents=True,exist_ok=True)
                with t.extractfile(m) as fi,dest.open('xb') as fo:shutil.copyfileobj(fi,fo,1024*1024)
                controls[name]=sha(dest)
                continue
            # Inputs for the convergence scanner.
            if (name.startswith('slurm_logs/') and name.endswith('.out')) or (name.startswith('runs/') and name.endswith('/metrics.json')):
                dest=work.joinpath(*rel.parts);dest.parent.mkdir(parents=True,exist_ok=True)
                with t.extractfile(m) as fi,dest.open('xb') as fo:shutil.copyfileobj(fi,fo,1024*1024)
                extracted[name]=sha(dest)
                if len(extracted)%1000==0:print(f'Extracted {len(extracted)} scan inputs',flush=True)
    assert manifest is not None and set(manifest)==seen-{'capture_manifest_sha256.json'}
    assert len(extracted)==8000 and all(manifest[k]==v for k,v in extracted.items())
    assert set(controls)==selected and all(manifest[k]==v for k,v in controls.items())
    print('8000 log and metrics hashes verified; scanning publication records.',flush=True)
    if controls: print(f'{len(controls)} selected waveform/checkpoint hashes verified.',flush=True)
    gen=generator();gen.REPO=work;gen.ROOT_MAIN=work/'runs/firstorder-rwa-10us-bw3-50k-rabi075-basis20-3000';gen.ROOT_EXTRA=work/'runs/firstorder-rwa-10us-bw3-50k-rabi075-basis20-extra1000'
    rows,hist=gen.scan();ref=endpoints()
    for g in GATES:
        assert rows[g]==ref[g], f'Endpoint discrepancy: {g}'
    out.mkdir(parents=True)
    with (out/'endpoints.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[GATES[0]][0]))
        writer.writeheader()
        for g in GATES: writer.writerows(rows[g])
    for g in GATES:
        seeds=sorted(hist[g]);pairs=[hist[g][s] for s in seeds];offset=np.r_[0,np.cumsum([len(x) for x,f in pairs])]
        np.savez_compressed(out/(g.lower()+'.npz'),physical_gate=g,seeds=np.array(seeds,dtype=np.int32),offset=offset,evaluation=np.concatenate([x for x,f in pairs]).astype(np.int32),fidelity=np.concatenate([f for x,f in pairs]))
    (out/'provenance.json').write_text(json.dumps({'raw_sha256':actual_sha,'archive_kind':archive_kind,'scan_inputs':len(extracted),'gate_seed_pairs':4000,'files':{p.name:sha(p) for p in out.glob('*.npz')}},indent=2)+'\n')
    print('PASS: all 4000 records match final endpoint CSV; compact convergence:',out)
if __name__=='__main__':main()
