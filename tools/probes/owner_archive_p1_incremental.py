#!/usr/bin/env python3
"""Matched immutable archive encoding benchmark; verify in independent process.

Reference directory must contain the pinned research `ziwago/research` modules.
Native code on both arms is this checkout. Only public SHD events are consumed.
"""
import argparse,hashlib,importlib,importlib.util,json,os,random,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.owner_archive.resource_owner_checkpoint import capture
from tools.probes.deep_research.owner_archive.streaming_owner_history import StreamingOwnerHistory
from tools.probes.deep_research.owner_archive.durable_owner_history import DurableOwnerHistoryReader,publish_atomic,sha

INDICES=(42,631,1709);FRAMES=96;DIM=64;WIDTH=64

def asset_sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def source(path):
    import h5py
    with h5py.File(path,'r') as f:
        for idx in INDICES:
            ts=np.asarray(f['spikes/times'][idx]);units=np.asarray(f['spikes/units'][idx])
            if not (np.all((ts>=0)&(ts<1.6)) and np.all((units>=0)&(units<700))):raise ValueError('source bounds; no cropping')
            grid=np.zeros((FRAMES,DIM),dtype=np.int32)
            np.add.at(grid,(np.floor(ts*FRAMES/1.6).astype(int),units.astype(int)*DIM//700),1)
            x=torch.from_numpy(np.log1p(grid).astype(np.float32)).clamp(0,.7)
            yield idx,x,data_sha256((torch.as_tensor(ts),torch.as_tensor(units))),len(ts)

def make(seed):
    a=GenesisSynapse(DIM,WIDTH,USSynapseCfg(density=.35),seed=seed);a.externally_clocked=True;a.learning_enabled=False;return a

def step(a,p,i):
    a.glutamine_rate=(1.,2.,16.,.01)[i%4]
    drive=data_sha256(a.drive(p[None]));a.advance_time((1.,.1,5.,1e-7)[i%4],s_pre=p,decay_weights=False,plasticity_enabled=False)
    return [drive,data_sha256(export_runtime_tree(a))]

def morph(a,seed):
    a.learning_enabled=True;a.advance_time(25.,s_pre=torch.zeros(DIM),decay_weights=False,plasticity_enabled=True,spend_resource=False)
    a.spine_health[a.mask]=.2;torch.manual_seed(seed);old=a.mask.clone()
    prune,grow=a.structural_plasticity(prune_thresh=.3,max_frac=.05,error_level=.5,bdnf=.6,allow_pruning=True,allow_sprouting=True)
    a.learning_enabled=False
    changed=int((old!=a.mask).sum());assert changed>0 and prune+grow>0
    return [prune,grow,changed]

def load_reference(root):
    path=root/'__init__.py';spec=importlib.util.spec_from_file_location('reference_archive_p1',path,submodule_search_locations=[str(root)])
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return (importlib.import_module(spec.name+'.streaming_owner_history').StreamingOwnerHistory,importlib.import_module(spec.name+'.resource_owner_checkpoint').ResourceOwnerCheckpoint)

@torch.no_grad()
def produce(path,reference,work):
    Ref,RefCheckpoint=load_reference(reference);refs={p.name:asset_sha(p) for p in sorted(reference.glob('*.py'))};out=[]
    for ordinal,(idx,x,raw_digest,events) in enumerate(source(path)):
        seed=5801+ordinal;a=make(seed);scope=data_sha256(('p1-public-shd',idx,seed,raw_digest,data_sha256(export_runtime_tree(a))))
        snaps=[];nexts=[];topo=[];capture_ns=0
        for i,p in enumerate(x):
            if i==12:topo=morph(a,seed+7)
            t=time.perf_counter_ns();snaps.append(capture(a,scope));capture_ns+=time.perf_counter_ns()-t
            nexts.append(step(a,p,i))
        row=dict(index=idx,seed=seed,scope=scope,raw_sha256=raw_digest,input_sha256=data_sha256(x),events=events,frame_sha256=[z.full_sha256 for z in snaps],next_receipts=nexts,topology=topo,capture_ns=capture_ns,arms=[])
        ref_snaps=[RefCheckpoint(**vars(z)) for z in snaps]
        for n in (24,96):
            for split in (False,True):
                times={'reference':[],'candidate':[]};blobs={}
                for rep in range(3):
                    for k in (('reference','candidate') if (rep+ordinal)%2==0 else ('candidate','reference')):
                        cls,zlist=(Ref,ref_snaps) if k=='reference' else (StreamingOwnerHistory,snaps)
                        t=time.perf_counter_ns();s=cls(scope,split=split,max_delta_depth=3,exact_receipt_each_append=False)
                        for z in zlist[:n]:s.append(z)
                        b=s.pack();times[k].append(time.perf_counter_ns()-t)
                        if k in blobs:assert blobs[k]==b
                        blobs[k]=b
                    assert blobs['reference']==blobs['candidate']
                b=blobs['candidate'];name=f'{idx}-{n}-{split}.bin';publish_atomic(work/name,b,sha(b))
                row['arms'].append(dict(n=n,split=split,bytes=len(b),sha256=sha(b),file=name,timing_ns=times,reference_median_ns=int(statistics.median(times['reference'])),candidate_median_ns=int(statistics.median(times['candidate'])),exact_same_archive=True))
        out.append(row);print('actual source',idx,flush=True)
    raw=json.dumps(dict(pid=os.getpid(),native_base='5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f',reference_source='6990a2144d48ebe8288675fbf3962b93e69c4141',reference_module_sha256=refs,asset_sha256=asset_sha(path),records=out,release_permitted=False),indent=2).encode();publish_atomic(work/'manifest.json',raw,sha(raw));print('manifest SHA',sha(raw),flush=True)

@torch.no_grad()
def verify(path,work,expected,out):
    raw=(work/'manifest.json').read_bytes();assert sha(raw)==expected;data=json.loads(raw);assert data['pid']!=os.getpid() and data['asset_sha256']==asset_sha(path)
    for (idx,x,raw_digest,_),row in zip(source(path),data['records'],strict=True):
        assert row['index']==idx and row['raw_sha256']==raw_digest and row['input_sha256']==data_sha256(x)
        for arm in row['arms']:
            reader=DurableOwnerHistoryReader.from_file(work/arm['file'],row['scope'],arm['sha256']);order=list(range(arm['n']));random.Random(580).shuffle(order)
            assert (reader.resource is not None)==arm['split'];seeks=[]
            for i in order:
                t=time.perf_counter_ns();tree=reader.frame(i);seeks.append(time.perf_counter_ns()-t)
                assert data_sha256(tree)==row['frame_sha256'][i]
                receiver=make(row['seed']);load_runtime_tree(receiver,tree,_reuse_current_tensors=True,_remove_missing_attributes=True)
                assert step(receiver,x[i],i)==row['next_receipts'][i]
            arm.update(exact_seeks=len(order),exact_next_steps=len(order),seek_median_ns=int(statistics.median(seeks)))
        print('independent verified',idx,flush=True)
    data['verifier_pid']=os.getpid();data['trusted_manifest_sha256']=expected;out.write_text(json.dumps(data,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset',type=Path,required=True);p.add_argument('--reference',type=Path);p.add_argument('--work',type=Path,required=True);p.add_argument('--verify',action='store_true');p.add_argument('--expected');p.add_argument('--out',type=Path);a=p.parse_args();torch.set_num_threads(1)
    if a.verify:verify(a.asset,a.work,a.expected,a.out)
    else:a.work.mkdir(parents=True,exist_ok=False);produce(a.asset,a.reference,a.work)
if __name__=='__main__':main()
