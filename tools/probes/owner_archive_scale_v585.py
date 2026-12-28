#!/usr/bin/env python3
"""Matched high-width isolated owner archives with Linux per-process peak RSS.

Each writer/reader arm is a fresh sequential subprocess. The parent records
sampled RSS and supervises an explicit stop limit; Linux ru_maxrss is the
worker's actual process high-water mark, not a logical tensor estimate. No
GPU, private checkpoint, user computer or whole-organism execution.
"""
from __future__ import annotations
import argparse,hashlib,json,os,random,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive.owner_source_identity import runtime_source_sha256,native_runtime_source_sha256,archive_package_source_sha256
from tools.probes.deep_research.owner_archive.resource_owner_checkpoint import capture
from tools.probes.deep_research.owner_archive.streaming_owner_history import StreamingOwnerHistory
from tools.probes.deep_research.owner_archive.durable_owner_history import pack,publish_atomic,sha,take_file
from tools.probes.deep_research.owner_archive.prepared_owner_archive import PreparedOwnerArchive
from tools.probes.deep_research.owner_archive import owner_restore_contract as guard

BINS=48;WIDTHS=(128,256,512);INDICES=(42,631);RSS_LIMIT_KIB=1_200_000;TIMEOUT=180


def rss(pid='self'):
    values={}
    for line in Path(f'/proc/{pid}/status').read_text().splitlines():
        if line.startswith(('VmRSS:','VmHWM:')):key,value=line.split(':',1);values[key]=int(value.split()[0])
    if pid=='self':values['ru_maxrss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return values


def asset_sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def source(asset,width,idx):
    import h5py
    with h5py.File(asset,'r') as f:
        ts=np.asarray(f['spikes/times'][idx]);units=np.asarray(f['spikes/units'][idx])
    if not (np.all((ts>=0)&(ts<1.6)) and np.all((units>=0)&(units<700))):raise ValueError('record domain; no cropping')
    grid=np.zeros((BINS,width),dtype=np.int32);np.add.at(grid,(np.floor(ts*BINS/1.6).astype(int),units.astype(int)*width//700),1)
    x=torch.from_numpy(np.log1p(grid).astype(np.float32)).clamp(0,.7)
    return x,data_sha256((torch.as_tensor(ts),torch.as_tensor(units))),len(ts)


def make(width,seed,density=.35):
    a=GenesisSynapse(width,width,USSynapseCfg(density=density),seed=seed);a.externally_clocked=True;a.learning_enabled=False;return a


def head(a):return data_sha256(export_runtime_tree(a))
def state(a):return head(a),guard.tensor_layout_sha256(export_runtime_tree(a)),vars(a),a.mask,a.cfg

def unchanged(a,b):
    s=state(a);assert s[:2]==b[:2] and s[2] is b[2] and s[3] is b[3] and s[4] is b[4]


def step(a,p,i):
    a.glutamine_rate=(1.,2.,16.,.01)[i%4];drive=data_sha256(a.drive(p[None]));a.advance_time((1.,.1,5.,1e-7)[i%4],s_pre=p,decay_weights=False,plasticity_enabled=False)
    return [drive,head(a)]


def morph(a,width,seed):
    a.learning_enabled=True;a.advance_time(25.,s_pre=torch.zeros(width),decay_weights=False,plasticity_enabled=True,spend_resource=False)
    a.spine_health[a.mask]=.2;torch.manual_seed(seed);old=a.mask.clone();prune,grow=a.structural_plasticity(prune_thresh=.3,max_frac=.05,error_level=.5,bdnf=.6,allow_pruning=True,allow_sprouting=True);a.learning_enabled=False
    changed=int((old!=a.mask).sum());assert changed>0 and prune+grow>0
    return [prune,grow,changed]


def seed_for(width,idx):return 585000+width+idx

@torch.no_grad()
def write(a):
    stages=dict(imported=rss());x,raw,events=source(a.asset,a.width,a.index);stages['input']=rss();seed=seed_for(a.width,a.index);owner=make(a.width,seed);stages['owner']=rss()
    runtime=runtime_source_sha256();scope=data_sha256(('v585-public-shd',a.width,a.index,seed,raw,head(owner)));mode=a.format=='split'
    builder=StreamingOwnerHistory(scope,split=mode,max_delta_depth=3,exact_receipt_each_append=False) if a.writer=='stream' else None
    retained=[];frames=[];topo=[];capture_ns=0;encode_ns=0;native_ns=0;t0=time.perf_counter_ns()
    for i,p in enumerate(x):
        if i==BINS//2:topo=morph(owner,a.width,seed+7)
        if i%2==0:
            t=time.perf_counter_ns();z=capture(owner,scope);layout=guard.tensor_layout_sha256(export_runtime_tree(owner));capture_ns+=time.perf_counter_ns()-t
            f=dict(i=i,full_sha256=z.full_sha256,layout_sha256=layout)
            if builder is None:retained.append(z)
            else:
                t=time.perf_counter_ns();result=builder.append(z);encode_ns+=time.perf_counter_ns()-t;assert result['full_sha256']==z.full_sha256
            del z
            frames.append(f)
        t=time.perf_counter_ns();next_=step(owner,p,i);native_ns+=time.perf_counter_ns()-t
        if i%2==0:frames[-1]['next']=next_
    stages['history']=rss();t=time.perf_counter_ns();blob=pack(retained,scope,split=mode,max_delta_depth=3) if builder is None else builder.pack();encode_ns+=time.perf_counter_ns()-t;stages['seal']=rss()
    digest=sha(blob);name=f'{a.width}-{a.index}-{a.format}-{a.writer}.bin';publish_atomic(a.work/name,blob,digest);stages['published']=rss()
    result=dict(pid=os.getpid(),restore_source_sha256=runtime,native_source_sha256=native_runtime_source_sha256(),archive_package_source_sha256=archive_package_source_sha256(),width=a.width,index=a.index,seed=seed,scope=scope,format=a.format,writer=a.writer,events=events,raw_sha256=raw,input_sha256=data_sha256(x),topology=topo,frames=frames,archive_bytes=len(blob),archive_sha256=digest,file=name,retained_checkpoints=len(retained),timing_ns=dict(capture=capture_ns,encode=encode_ns,native=native_ns,loop_to_publish=time.perf_counter_ns()-t0),rss_kib=stages,release_permitted=False)
    a.result.write_text(json.dumps(result,indent=2)+'\n')

@torch.no_grad()
def read(a):
    stages=dict(imported=rss());blob_meta=a.manifest.read_bytes();assert sha(blob_meta)==a.expected;row=json.loads(blob_meta);assert row['pid']!=os.getpid() and row['restore_source_sha256']==runtime_source_sha256() and row['native_source_sha256']==native_runtime_source_sha256() and row['archive_package_source_sha256']==archive_package_source_sha256()
    x,raw,events=source(a.asset,row['width'],row['index']);assert raw==row['raw_sha256'] and events==row['events'] and data_sha256(x)==row['input_sha256'];stages['input']=rss()
    blob=take_file(a.work/row['file']);assert sha(blob)==row['archive_sha256'];stages['archive_read']=rss()
    t=time.perf_counter_ns();prepared=PreparedOwnerArchive(blob,row['scope'],row['archive_sha256']) if a.reader=='prepared' else None;prep_ns=time.perf_counter_ns()-t;stages['reader_open']=rss()
    # The same 8 frame indices for each writer/reader format, deliberately
    # include both sides of the actual morphology and final state vicinity.
    order=[0,5,11,12,13,17,21,23];random.Random(585).shuffle(order);times=[];observations=[]
    for j in order:
        f=row['frames'][j];r=make(row['width'],row['seed']);rng=torch.random.get_rng_state().clone();t=time.perf_counter_ns();b=guard.bind_owner_restore(r,expected_head_sha256=head(r),scope=row['scope'],artifact_sha256=row['archive_sha256'],expected_runtime_source_sha256=row['restore_source_sha256'],frame_index=j,source_layout_sha256=f['layout_sha256']);bt=time.perf_counter_ns()-t
        t=time.perf_counter_ns()
        if prepared is None:guard.restore_archive_into(r,blob,j,binding=b)
        else:guard.restore_prepared_archive_into(r,prepared,j,binding=b)
        rt=time.perf_counter_ns()-t;assert b.consumed and head(r)==f['full_sha256'] and guard.tensor_layout_sha256(export_runtime_tree(r))==f['layout_sha256'] and torch.equal(torch.random.get_rng_state(),rng)
        assert step(r,x[f['i']],f['i'])==f['next'];times.append(dict(frame=j,bind_ns=bt,restore_ns=rt));observations.append(rss())
    stages['after_seeks']=rss()
    # Real same-geometry mismatched receiver configuration and a strict
    # smaller owner budget; the old receiver remains unmodified.
    j=12;f=row['frames'][j];bad=make(row['width'],row['seed'],density=.6);old=state(bad);b=guard.bind_owner_restore(bad,expected_head_sha256=old[0],scope=row['scope'],artifact_sha256=row['archive_sha256'],expected_runtime_source_sha256=row['restore_source_sha256'],frame_index=j,source_layout_sha256=f['layout_sha256'])
    try:
        if prepared is None:guard.restore_archive_into(bad,blob,j,binding=b)
        else:guard.restore_prepared_archive_into(bad,prepared,j,binding=b)
    except ValueError as exc:assert 'configuration' in str(exc)
    else:raise RuntimeError('wrong config accepted')
    unchanged(bad,old);assert not b.consumed
    r=make(row['width'],row['seed']);old=state(r)
    try:guard.bind_owner_restore(r,expected_head_sha256=old[0],scope=row['scope'],artifact_sha256=row['archive_sha256'],expected_runtime_source_sha256=row['restore_source_sha256'],frame_index=j,max_owner_bytes=1024)
    except ValueError as exc:assert 'budget' in str(exc)
    else:raise RuntimeError('tiny owner budget accepted')
    unchanged(r,old);stages['after_checks']=rss()
    result=dict(pid=os.getpid(),producer_pid=row['pid'],manifest_sha256=a.expected,width=row['width'],index=row['index'],format=row['format'],reader=a.reader,archive_sha256=row['archive_sha256'],archive_bytes=len(blob),exact_guarded_restores=len(order),exact_layouts=len(order),exact_next_steps=len(order),rng_unchanged=len(order),refusals=2,preparation_ns=prep_ns,timing_ns=times,per_seek_rss_kib=observations,rss_kib=stages,index_stats=None if prepared is None else dict(raw_index_bytes=prepared.raw_index_bytes,index_nodes=prepared.index_nodes),release_permitted=False)
    a.result.write_text(json.dumps(result,indent=2)+'\n')


def launch(cmd,log):
    started=time.monotonic();sampled=0;blocked=None
    with log.open('wb') as f:
        p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
        try:
            while p.poll() is None:
                try:sampled=max(sampled,rss(p.pid).get('VmRSS',0))
                except FileNotFoundError:pass
                if sampled>RSS_LIMIT_KIB:blocked='supervisor RSS stop';p.kill();break
                if time.monotonic()-started>TIMEOUT:blocked='supervisor timeout';p.kill();break
                time.sleep(.05)
        finally:code=p.wait()
    return dict(exit_code=code,supervisor_max_sampled_rss_kib=sampled,elapsed_s=time.monotonic()-started,blocked=blocked,log=log.name)


def orchestrate(a):
    if sys.platform!='linux':raise RuntimeError('Linux procfs/RUSAGE_SELF qualification only')
    a.work.mkdir(parents=True,exist_ok=False);results=[];base=[sys.executable,str(Path(__file__).resolve()),'--asset',str(a.asset),'--work',str(a.work)]
    panels=[(w,i) for w in WIDTHS for i in INDICES] if not a.pilot else [(128,42)]
    for width,idx in panels:
        row=dict(width=width,index=idx,writers=[],readers=[])
        for mode in ('full','split'):
            source_row=None
            for writer in ('batch','stream') if (idx+width)%2==0 else ('stream','batch'):
                name=f'{width}-{idx}-{mode}-{writer}';result=a.work/(name+'.json')
                run=launch(base+['--worker','write','--width',str(width),'--index',str(idx),'--format',mode,'--writer',writer,'--result',str(result)],a.work/(name+'.log'))
                run.update(format=mode,writer=writer)
                if run['exit_code']==0 and result.is_file():
                    run['result']=json.loads(result.read_text())
                    if writer=='stream':source_row=result
                elif not run['blocked']:run['failure_tail']=(a.work/run['log']).read_text()[-2000:]
                row['writers'].append(run);print('writer',name,run['exit_code'],flush=True)
            completed=[r['result'] for r in row['writers'] if r['format']==mode and 'result' in r]
            if len(completed)==2:
                assert completed[0]['archive_sha256']==completed[1]['archive_sha256'] and completed[0]['frames']==completed[1]['frames'] and completed[0]['scope']==completed[1]['scope']
            if source_row:
                receipt=sha(source_row.read_bytes())
                for reader in ('one_shot','prepared'):
                    name=f'{width}-{idx}-{mode}-{reader}';result=a.work/(name+'.json')
                    run=launch(base+['--worker','read','--reader',reader,'--manifest',str(source_row),'--expected',receipt,'--result',str(result)],a.work/(name+'.log'));run.update(format=mode,reader=reader)
                    if run['exit_code']==0 and result.is_file():run['result']=json.loads(result.read_text())
                    elif not run['blocked']:run['failure_tail']=(a.work/run['log']).read_text()[-2000:]
                    row['readers'].append(run);print('reader',name,run['exit_code'],flush=True)
        # Cross-format controls are independent writers on the same real
        # source; every captured frame/layout/next state must match.
        successful=[r['result'] for r in row['writers'] if 'result' in r]
        if successful:
            assert all(x['scope']==successful[0]['scope'] and x['frames']==successful[0]['frames'] and x['topology']==successful[0]['topology'] for x in successful)
        results.append(row)
        a.out.write_text(json.dumps(dict(asset_sha256=asset_sha(a.asset),native_main='0a8d6dcdc1cdc72f187ac3b916e3bac7499c84ed',rss_limit_kib=RSS_LIMIT_KIB,timeout_s=TIMEOUT,panels=results,pilot=a.pilot,release_permitted=False),indent=2)+'\n')


def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--asset',type=Path,required=True);q.add_argument('--work',type=Path,required=True);q.add_argument('--out',type=Path);q.add_argument('--pilot',action='store_true');q.add_argument('--worker',choices=['write','read']);q.add_argument('--width',type=int);q.add_argument('--index',type=int);q.add_argument('--format',choices=['full','split']);q.add_argument('--writer',choices=['batch','stream']);q.add_argument('--reader',choices=['one_shot','prepared']);q.add_argument('--manifest',type=Path);q.add_argument('--expected');q.add_argument('--result',type=Path);a=q.parse_args();torch.set_num_threads(1)
    if a.worker=='write':write(a)
    elif a.worker=='read':read(a)
    else:orchestrate(a)
if __name__=='__main__':main()
