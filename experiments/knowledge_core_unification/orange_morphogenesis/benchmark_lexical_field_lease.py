"""M323 actual stock Flat lexical HDC path fields, validated full read vs
owner-scoped lease. Per-scope version/cue check, full verification at open,
identical field bytes; actual source withdrawal invalidates all old leases.
Timing detached reader only, not cortical step throughput.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .lexical_path_field import LexicalPathField
from .lexical_field_lease import LexicalFieldLease
from .benchmark_oewn_relation_composition import oracle
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL

def run(core,seed,data):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;a,key,keys,fixed=prepare(core,seed,data,transactional_index=True);f=LexicalPathField(a);l=a.lexical.pin();p=a.paths.pin();rng=np.random.default_rng(seed+323000);roles=('hypernym','hypernym');cases=[]
    for i in rng.permutation(sorted(membership)):
        if len(membership[i])!=1:continue
        sid=next(iter(membership[i]));paths,un=oracle(graph,sid,roles)
        if not paths or un:continue
        cue=key(vocab[i]);x=f.read(cue,(),roles,expected_lexical=l,expected_paths=p)
        if x is None or not np.linalg.norm(x.field)>0:continue
        cases.append((cue,x))
        if len(cases)>=16:break
    assert len(cases)>=8;times={};opens=time.perf_counter();leases=[LexicalFieldLease(f,x,cue,(),expected_lexical=l,expected_paths=p) for cue,x in cases];open_seconds=time.perf_counter()-opens;rounds=48;checks=0
    for mode in ('full','lease') if seed%2 else ('lease','full'):
        t=time.perf_counter()
        for _ in range(rounds):
            for i,(cue,x) in enumerate(cases):
                if mode=='full':
                    y=f.read(cue,(),roles,expected_lexical=l,expected_paths=p);assert y.field_pin==x.field_pin and np.array_equal(y.field,x.field)
                else:
                    with leases[i].current(f,cue,()) as y:assert y is not None and np.array_equal(y,x.field);checks+=1
        times[mode]=time.perf_counter()-t
    x=cases[0][1];path=x.query.paths[0][-1].paths[0];sub=path[1];dest=path[2];s=next(s for s in sources if s.subject==sub);p2=a.paths.revoke(sub,roles[1],dest,expected_pin=p,expected_source=s.digest());stale=unaffected=affected=0
    for q,(cue,x) in zip(leases,cases):
        with q.current(f,cue,()) as y:assert y is None;stale+=1
        new=f.read(cue,(),roles,expected_lexical=l,expected_paths=p2)
        if new is not None:
            y=LexicalFieldLease(f,new,cue,(),expected_lexical=l,expected_paths=p2)
            with y.current(f,cue,()) as z:assert np.array_equal(z,new.field)
            unaffected+=int(np.array_equal(new.field,x.field));affected+=int(not np.array_equal(new.field,x.field))
    assert input_weights(core)==fixed;return dict(seed=seed,cases=len(cases),rounds=rounds,exact_reads=checks,coordinate_checks=checks*256,full_seconds=times['full'],lease_seconds=times['lease'],open_seconds=open_seconds,speedup=times['full']/times['lease'],stale_refusals=stale,unaffected_fields=unaffected,affected_fields=affected)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);panels=[]
    for seed in (323101,323112,323121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='stock Flat cue source-qualified lexical path field owner-scoped lease vs repeated full validation; actual source revoke, detached CPU',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
