#!/usr/bin/env python3
"""Preserve complete native results, deterministic lossless raw shards and analysis."""
from pathlib import Path
import argparse,gzip,json,hashlib
from analyze import analysis,aggregate

def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--dest',type=Path,default=Path(__file__).parent);p.add_argument('--aggregate-only',action='store_true');a=p.parse_args()
    raw=a.raw.read_bytes();lines=raw.splitlines(keepends=True);rows=[json.loads(line) for line in lines]
    starts=[r for r in rows if r['stage']=='start']
    if len(starts)!=2 or any(r['native_runtime']!=['003a085b4991901acf1adcf17ad90efb8e6b8892c0844030ba277f76455ae033',236] or r['wave5_runner_sha256']!='192d36fe6793b0511ab4ea962dd50a41c1f76fd6f0bc2e060f34c9f6cb504152' or r['shape']!=[2,128] or r['vocab']!=50257 or r['device']!='cpu' for r in starts):raise ValueError('native source, shape or CPU contract mismatch')
    if any(not r['report']['observed_rollout_receipts_verified'] or r['report']['registered_vocab_count']!=50257 or r['report']['release_permitted'] for r in rows if 'report' in r):raise ValueError('invalid native report provenance')
    owners={r['seed']:r['owner_sha'] for r in starts}
    if len(set(owners.values()))!=2 or any(r['owner_sha']!=owners[r['seed']] for r in rows if r['stage']=='before_A') or any(r['owner']!=owners[r['seed']] for r in rows if r['stage'] in ('arm_restored','complete')):raise ValueError('independent seed / exact owner mismatch')
    result=analysis(rows)
    if result['seeds']!=[8311,8317] or len(result['arms'])!=6 or any(not v['arm_restored'] or not v['no_grant'] or set(v['stage_counts'])!={'after_A','after_B'} for v in result['arms']):raise ValueError('incomplete or unrestored native run')
    if len([r for r in rows if r['stage']=='complete'])!=2:raise ValueError('incomplete seeds')
    a.dest.mkdir(parents=True,exist_ok=True)
    ag=aggregate(result)
    if any(v['training']['ticks']!=232 or v['restored']!=2 or v['no_grant']!=2 or v['stages']['after_A']['all']['cases']!=8 or v['stages']['after_B']['all']['cases']!=20 for v in ag.values()):raise ValueError('incomplete matched panel or tick budget')
    for r in rows:
        if r['stage']=='complete':
            ag.setdefault('native_seed_completion',[]).append({k:v for k,v in r.items() if k not in ('report','route_records')})
    # Compact derived per-arm/factor metrics for review even before sharing raw receipts.
    diag=[]
    for arm in result['arms']:
        diag.append({k:arm[k] for k in ('seed','mode','arm_restored','no_grant','training','credit','D7','retention')})
        diag[-1]['contrast']=[{k:v for k,v in c.items() if k!='top_ids'} for c in arm['contrast']]
        diag[-1]['factors']=[{k:v for k,v in f.items() if k not in ('post_owner','training')} for f in arm['factors']]
        diag[-1]['stage_counts']={k:v['counts'] for k,v in arm['stage_counts'].items()}
    (a.dest/'native_cpu_diagnostics.json').write_text(json.dumps(diag,indent=2,sort_keys=True,allow_nan=False)+'\n')
    ag['owner_pins_verified']=True
    ag['native_prediction_receipts_verified']=True
    ag['raw_sha256']=hashlib.sha256(raw).hexdigest()
    ag['raw_bytes']=len(raw)
    (a.dest/'native_cpu_aggregate.json').write_text(json.dumps(ag,indent=2,sort_keys=True,allow_nan=False)+'\n')
    if a.aggregate_only:return
    files=[];groups={};order={'full':0,'frame':1,'wave4':2}
    for r,line in zip(rows,lines):
        mode=r.get('mode')
        if r['stage']=='start':idx=0
        elif r['stage']=='complete':idx=2
        elif r['stage']!='fallback_stock':idx=order[mode]
        key=(r['seed'],idx);groups.setdefault(key,bytearray()).extend(line)
    # Chunk by byte position only if necessary to bound artifact transfer;
    # reconstruct the exact JSONL by concatenating *decompressed* shards.
    for (seed,idx),data in groups.items():
        n=0
        for off in range(0,len(data),480000):
            path=a.dest/f'native_cpu_seed{seed}_{idx:02d}_{list(order)[idx]}_{n:02d}.jsonl.gz'
            path.write_bytes(gzip.compress(data[off:off+480000],mtime=0));files.append(path);n+=1
    assert b''.join(gzip.decompress(x.read_bytes()) for x in sorted(files))==raw
    summary=json.dumps(dict(**result,aggregate=ag),sort_keys=True,allow_nan=False)+'\n'
    (a.dest/'native_cpu_summary.json.gz').write_bytes(gzip.compress(summary.encode(),mtime=0))
    print(f'{len(result["arms"])} complete arms; {len(files)} shards; {len(raw)} raw bytes, sha256={ag["raw_sha256"]}')
if __name__=='__main__':main()
