#!/usr/bin/env python3
"""Matched strict restore benchmark, V581 reference vs exact V582 optimizations."""
from __future__ import annotations
import argparse,cProfile,hashlib,importlib,importlib.util,json,os,pstats,random,statistics,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.owner_archive_p1_incremental import source,make,step,asset_sha
from tools.probes.owner_archive_restore_v581 import head,state,unchanged
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256 as reference_source
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.research import owner_restore_contract as candidate
from ziwago.research.owner_source_identity import runtime_source_sha256 as fast_source
from ziwago.research.durable_owner_history import sha,take_file


def load_reference(root):
    p=root/'__init__.py';spec=importlib.util.spec_from_file_location('reference_v581',p,submodule_search_locations=[str(root)]);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return importlib.import_module(spec.name+'.owner_restore_contract')


def binding(mod,r,row,fmt,i):
    return mod.bind_owner_restore(r,expected_head_sha256=head(r),scope=row['scope'],artifact_sha256=fmt['sha256'],expected_runtime_source_sha256=row['runtime_source_sha256'],frame_index=i,source_layout_sha256=row['layout_sha256'][i])


def source_comparison(pin):
    result={'reference':[],'candidate':[]}
    for i in range(12):
        for k,fn in ((('reference',reference_source),('candidate',fast_source)) if i%2==0 else (('candidate',fast_source),('reference',reference_source))):
            t=time.perf_counter_ns();actual=fn();result[k].append(time.perf_counter_ns()-t);assert actual==pin
    return result


def compare_profile(mod,row,fmt,blob):
    p=cProfile.Profile()
    for i in (3,20,45,95,12,70,23,54):
        r=make(row['seed']);b=binding(mod,r,row,fmt,i);p.runcall(mod.restore_archive_into,r,blob,i,binding=b)
    s=pstats.Stats(p);rows=[]
    for (fn,line,name),(cc,nc,tt,ct,_) in sorted(s.stats.items(),key=lambda x:-x[1][3])[:30]:
        rows.append(dict(file=Path(fn).name,line=line,name=name,calls=nc,self_s=tt,cumulative_s=ct))
    return dict(total_s=s.total_tt,total_calls=s.total_calls,top=rows)


def check_refusals(mod,row,fmt,blob,x):
    i=16;r=make(row['seed']);b=binding(mod,r,row,fmt,i);old=state(r)
    def fail(receiver,data,index,intent,prior,match):
        try:mod.restore_archive_into(receiver,data,index,binding=intent)
        except ValueError as err:assert match in str(err)
        else:raise RuntimeError('invalid request accepted')
        unchanged(receiver,prior);assert not intent.consumed
    fail(r,blob,i+1,b,old,'binding');fail(r,blob[:-1]+bytes([blob[-1]^1]),i,b,old,'receipt');foreign=make(row['seed']);fail(foreign,blob,i,b,state(foreign),'binding');step(r,x[0],0);fail(r,blob,i,b,state(r),'stale')
    r=make(row['seed']);b=binding(mod,r,row,fmt,i);mod.restore_archive_into(r,blob,i,binding=b);old=state(r)
    try:mod.restore_archive_into(r,blob,i,binding=b)
    except ValueError:unchanged(r,old)
    else:raise RuntimeError('consumed binding accepted')
    return 5

@torch.no_grad()
def run(asset,work,expected,out,ref_dir):
    raw=(work/'manifest.json').read_bytes();assert sha(raw)==expected;data=json.loads(raw);assert data['pid']!=os.getpid() and data['asset_sha256']==asset_sha(asset)
    ref=load_reference(ref_dir);pins={r['runtime_source_sha256'] for r in data['records']};assert len(pins)==1;pin=pins.pop();sc=source_comparison(pin)
    all_rows=[];profiles={};rng=random.Random(582);sources=list(source(asset));assert len(sources)==len(data['records'])
    for ordinal,((idx,x,raw_digest,_),row) in enumerate(zip(sources,data['records'],strict=True)):
        assert row['index']==idx and row['raw_sha256']==raw_digest and row['input_sha256']==data_sha256(x)
        distinct=rng.sample(range(len(x)),24);nearby=[48,49,50,48,51,50,52,49]*3
        for mode,fmt in row['formats'].items():
            blob=take_file(work/fmt['file']);assert sha(blob)==fmt['sha256'];neg={}
            if ordinal==0:
                profiles[mode]={k:compare_profile(mod,row,fmt,blob) for k,mod in [('reference',ref),('candidate',candidate)]}
            for k,mod in [('reference',ref),('candidate',candidate)]:neg[k]=check_refusals(mod,row,fmt,blob,x)
            for workload,order in [('distinct',distinct),('nearby_repeat',nearby)]:
                times=[]
                for rep in range(2):
                    for j,i in enumerate(order):
                        pair=dict(frame=i,repeat=rep)
                        for k,mod in ((('reference',ref),('candidate',candidate)) if (rep+j+ordinal)%2==0 else (('candidate',candidate),('reference',ref))):
                            r=make(row['seed']);rng_state=torch.random.get_rng_state().clone();t=time.perf_counter_ns();b=binding(mod,r,row,fmt,i);bt=time.perf_counter_ns()-t
                            t=time.perf_counter_ns();assert mod.restore_archive_into(r,blob,i,binding=b) is r;rt=time.perf_counter_ns()-t
                            assert b.consumed and head(r)==row['frame_sha256'][i] and candidate.tensor_layout_sha256(export_runtime_tree(r))==row['layout_sha256'][i] and torch.equal(torch.random.get_rng_state(),rng_state)
                            assert step(r,x[i],i)==row['next_receipts'][i]
                            pair[k]=dict(bind_ns=bt,restore_ns=rt,total_ns=bt+rt)
                        times.append(pair)
                all_rows.append(dict(index=idx,mode=mode,workload=workload,archive_sha256=fmt['sha256'],archive_bytes=fmt['bytes'],distinct_indices=len(set(order)),pairs=times,negative_refusals=neg if workload=='distinct' else None))
        print('matched actual source',idx,flush=True)
    result=dict(receiver_main='a352312e1feddc8a0db04be4af42655a156bafc4',reference_branch='0a682159bed1b95a6b3957d5ff15aa23b1bc8172',producer_manifest_sha256=expected,producer_pid=data['pid'],verifier_pid=os.getpid(),runtime_source_sha256=pin,reference_module_sha256={p.name:asset_sha(p) for p in sorted(ref_dir.glob('*.py'))},source_fingerprint_timings_ns=sc,profile=profiles,rows=all_rows,release_permitted=False)
    out.write_text(json.dumps(result,indent=2)+'\n')


def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--asset',type=Path,required=True);q.add_argument('--work',type=Path,required=True);q.add_argument('--expected',required=True);q.add_argument('--reference',type=Path,required=True);q.add_argument('--out',type=Path,required=True);a=q.parse_args();torch.set_num_threads(1);run(a.asset,a.work,a.expected,a.out,a.reference)
if __name__=='__main__':main()
