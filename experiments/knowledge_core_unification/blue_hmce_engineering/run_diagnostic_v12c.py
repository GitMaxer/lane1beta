#!/usr/bin/env python3
"""Fresh3601 strict passive parity fieldwise diagnosis ONLY; no phase/efficacy.
No global callback or runtime modification. V12b failure kept intact.
"""
import argparse,contextlib,gzip,hashlib,json,random,resource,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
for p in (BASE/'next_native',BASE/'blue_hmce_native',HERE):sys.path.insert(0,str(p))
import run_native as rn
import run_acquisition_v12b as v12b
from passive_acquisition_v12c import PassiveScope,source_scope_no_reencode
from owner_diff_v12c import snapshot_fields,diff_fields
from parity_metadata_v12b import training_parity_fingerprint
from acquisition_v12 import h
from typed_geometry import require,sha,canon
SEED=3601;ARMS=('bare_A','bare_B','source_only_old','old_clone_source','passive_original_no_reencode')
class BareSourceScope(v12b.BareScope):
    def __init__(self):super().__init__();self.mode='bare_with_source_observer'
    def prepared(self,s,ids):require(type(ids)is tuple and s.raw,'actual source only, no teacher writer')
def pins():
    p=json.loads((HERE/'V12C_SOURCE_PINS.json').read_text())
    for k,v in p.items():require(sha((BASE/k).read_bytes())==v,'exact source pins '+k)
    return p
def fields_file(out,arm,fields):
    p=out/(arm+'.fields.json.gz');b=canon(fields)
    with p.open('xb')as f:
        with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0)as g:g.write(b)
    return dict(file=p.name,raw_sha=sha(b),raw_bytes=len(b),gzip_sha=sha(p.read_bytes()),gzip_bytes=p.stat().st_size,fields=fields['n'],field_merkle=fields['field_merkle'])
def train_arm(core,Pair,probe,by,arm,emit,guard):
    if arm in ('bare_A','bare_B'):
        scope=v12b.BareScope();ctx=contextlib.nullcontext()
    elif arm=='source_only_old':
        scope=BareSourceScope();ctx=v12b.exact_source_scope(core,scope,probe,by,emit)
    elif arm=='old_clone_source':
        return v12b.train(core,Pair,probe,1,'stock_observe',by,emit,guard)
    elif arm=='passive_original_no_reencode':
        scope=PassiveScope(core.spiking_language_loop,{f'wave1-{i}-{r["key"]}':by[r['key']]for i,r in enumerate(probe)})
        ctx=source_scope_no_reencode(core,scope,probe,by,emit,rn.ar.hook)
    else:raise ValueError('unknown diagnostic arm')
    with ctx:tr=rn.ar.train(core,Pair,probe,1,scope,emit,guard)
    return tr,scope.rows
def run(a,emit):
    pinfiles=pins();torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve())
    by,rows,direct=v12b.source_inventory()
    if a.verify_only:
        from salience_fixture_v9 import Fixture
        f=Fixture(a.repo.resolve(),a.assets.resolve()/'data/gpt2',seed=SEED)
        v12b.freeze(lambda p:f.tokenize(p.encode())[0],lambda ids:b''.join(bytes(f.tok._GPT2_BYTE_DECODER[c]for c in f.rev[i])for i in ids).decode(),rows+direct)
        print('V12C_SOURCE_ASSET_RUNTIME_PASS',len(rows),len(direct));return
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    start=time.monotonic();require(rn.ar.available()>=3145728,'bounded owner start')
    def guard():require(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded diagnostic owner')
    core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        v12b.freeze(core.encode_text,lambda ids:core.decode_tokens(list(ids)),rows+direct)
        tr=[r for r in rows if r['split']=='train'];groups=sorted({tuple(r['group'])for r in tr});buckets=[[r for r in tr if tuple(r['group'])==g]for g in groups]
        require(len(groups)==4 and all(len(g)==12 for g in buckets),'same exact V12b source probe')
        probe=[g[0]for g in buckets]
        owner=nr.digest(core);W=h(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick)
        saved=core.export_runtime_state();rng=torch.get_rng_state().clone();py=random.getstate();np_rng=np.random.get_state()
        def restore():
            core.load_runtime_state(saved,remove_missing_attributes=True);torch.set_rng_state(rng);random.setstate(py);np.random.set_state(np_rng)
            require(nr.digest(core)==owner and h(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==tick,'exact same pristine owner/W/tick restore')
        initial=snapshot_fields(core.export_runtime_state(reuse_tensors=True,versions={}),nr.data_sha256)
        require(initial['raw_owner']==owner,'actual starting full owner digest')
        initial_index=fields_file(a.fields,'pristine',initial);del initial
        emit(dict(stage='start',seed=SEED,source_pins=pinfiles,runtime=rn.ar.RUNTIME,arms=ARMS,owner=owner,W=W,tick=tick,probe=probe,
                  pristine_fields=initial_index,scope='diagnostic only: full raw leaf fingerprint; no actual phase witness until strict parity'))
        base_fields=None;base=None;out={}
        for arm in ARMS:
            restore();guard();before=nr.digest(core);local=[]
            def arm_emit(z):local.append(z);emit(dict(z,arm=arm))
            t,wr=train_arm(core,Pair,probe,by,arm,arm_emit,guard)
            credit=[z for z in local if z['stage']=='native_pair_credit']
            snapshot=core.export_runtime_state(reuse_tensors=True,versions={})
            meta=training_parity_fingerprint(snapshot,[z['pair_id']for z in credit],nr.data_sha256)
            current=snapshot_fields(snapshot,nr.data_sha256);require(current['raw_owner']==meta['raw_owner']==nr.digest(core),'actual raw full owner retained')
            pos=dict(**meta,W=h(core.spiking_language_loop.w_projector),ticks=t['physical_ticks'],native=t['native'],pair_credit=[z['actual']for z in credit])
            ix=fields_file(a.fields,arm,current)
            if base is None:
                base=pos;base_fields=current;diff=None;exact=True;mismatches=[]
            else:
                diff=diff_fields(base_fields,current,[z['path']for z in base['timestamps']])
                keys=set(base)-{'raw_owner','timestamps'}
                mismatches=sorted(k for k in keys if base[k]!=pos[k])
                exact=not mismatches and diff['exact_non_timestamp_fields']
            status=dict(stage='arm_diagnostic',arm=arm,before=before,after=pos,fields=ix,compared_to='bare_A',strict_parity=exact,mismatches=mismatches,field_diff=diff)
            emit(status);out[arm]=dict(strict_parity=exact,mismatches=mismatches,non_timestamp_paths=[]if diff is None else[z['path']for z in diff['non_timestamp_differences']],
                raw_owner=pos['raw_owner'],normalized_owner=pos['normalized_owner'],W=pos['W'],ticks=pos['ticks'],native=pos['native'])
            if arm!='bare_A':del current
            del snapshot,local
            restore()
        # Bare repeat MUST match independent same-start owner, not simply assume
        # observer is culprit. A mismatched historical clone stays failed.
        gate=out['bare_B']['strict_parity']and out['passive_original_no_reencode']['strict_parity']
        emit(dict(stage='terminal',status='PASS_NEW_PASSIVE_STRICT_PARITY'if gate else'FAIL_STRICT_PARITY',
            old_clone_parity=out['old_clone_source']['strict_parity'],baseline_repeat=out['bare_B']['strict_parity'],new_passive_parity=out['passive_original_no_reencode']['strict_parity'],
            source_only_old_parity=out['source_only_old']['strict_parity'],outcomes=out,phase_witness_started=False,actual_owner_restored=nr.digest(core)==owner,
            wall=time.monotonic()-start,release_permitted=False))
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',type=Path);p.add_argument('--fields',type=Path);p.add_argument('--seconds',type=int,default=1200);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    if a.verify_only:require(a.out is None and a.fields is None,'verify-only no owner');run(a,print)
    else:
        require(a.out is not None and a.fields is not None,'diagnostic receipts and full field fingerprints required');a.fields.mkdir(parents=True,exist_ok=False)
        with a.out.open('x')as file:
            def emit(r):file.write(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');file.flush()
            try:run(a,emit)
            except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),phase_witness_started=False,release_permitted=False));raise
