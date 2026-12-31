"""M308 true Flat 64D sensory cue path qualification, full 19,963 lexical
and 107,519 synset competition; no physical step or output training yet.
Three independently initialized organisms, ordinary sensory method, exact
same native weights and clock. Actual source graph only audit.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .benchmark_oewn_relation_composition import oracle
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL

def run(core,seed,data):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;start=time.perf_counter();a,key,keys,fixed=prepare(core,seed,data);prep=time.perf_counter()-start;lp=a.lexical.pin();pp=a.paths.pin();rng=np.random.default_rng(seed+308000);chosen=[];roles=('hypernym','hypernym')
    for lo,hi in ((1,1),(2,4),(5,8),(9,100000)):
        v=sorted(i for i,s in membership.items() if lo<=len(s)<=hi);chosen+=list(map(int,rng.choice(v,min(16,len(v)),replace=False)))
    results=[];before={};clock=int(core.chemistry.tick)
    for i in chosen:
        cue=key(vocab[i]);x=a.query(cue,(),roles,expected_lexical=lp,expected_paths=pp);k=len(membership[i]);r=dict(senses=k,qualified=False,paths=0,exact_sets=0,unresolved=0,bounded_refused=False,correct_row=False,raw_key_exact=np.array_equal(cue,keys[i]))
        if x is not None and x.lexical.membership_receipt is not None:
            assert x.lexical.lexical_receipt.row==i and {v[0] for v in x.lexical.hypotheses}==membership[i];assert a.verify(x,cue,(),expected_lexical=lp,expected_paths=pp);r['qualified']=True;r['correct_row']=True;r['bounded_refused']=x.status=='sense-limit'
            for sid,score,proof,y in x.paths:
                gold,un=oracle(graph,sid,roles);assert set(y.paths)<=set(gold);r['paths']+=len(y.paths);r['exact_sets']+=int(y.paths==gold and un==(y.status=='unresolved'));r['unresolved']+=int(y.status=='unresolved')
            before[i]=x
        results.append(r)
    targets=[y.paths[0] for x in before.values() for sid,score,proof,y in x.paths if len(y.paths)>0];stale=unaffected=correct=changed=0
    if targets:
        target=targets[0];sub=target[1];dest=target[2];s=next(s for s in sources if s.subject==sub);npin=a.paths.revoke(sub,roles[1],dest,expected_pin=pp,expected_source=s.digest());mut=graph.copy();mut[sub]=graph[sub]-{(roles[1],dest)}
        for i,x in before.items():
            cue=key(vocab[i]);assert a.query(cue,(),roles,expected_lexical=lp,expected_paths=pp) is None;stale+=1;y=a.query(cue,(),roles,expected_lexical=lp,expected_paths=npin);assert y.lexical==x.lexical;correct+=1
            for ss,score,proof,z in y.paths:
                gold,un=oracle(mut,ss,roles);assert set(z.paths)<=set(gold);oldz=next(v[3] for v in x.paths if v[0]==ss)
                if all(p[0]!=sub for p,w in oldz.witnesses) and not any(p and p[-1]==sub for d,p,status in oldz.unresolved):assert z.paths==oldz.paths and z.witnesses==oldz.witnesses;unaffected+=1
                else:changed+=1
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock;return dict(seed=seed,native_mode=core.temporal_mode,clock_unchanged=True,source_keys=len(keys),atlas_identities=len(a.paths.atlas.ids),prepare_seconds=prep,queries=len(chosen),results=results,withdrawal=dict(performed=bool(targets),stale_refusals=stale,lexical_unchanged=correct,unaffected_sets=unaffected,dependent_sets=changed))
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);panels=[]
    for seed in (308101,308111,308121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data);panels.append(x);print(seed,{k:sum(r[k] for r in x['results']) for k in ('qualified','paths','exact_sets','unresolved','bounded_refused')},x['withdrawal'],flush=True)
        finally:core.close()
        report=dict(scope='ordinary Flat compute_stimulus_vec64 -> current corpus and OEWN typed HDC paths, frozen input weights and unchanged clock',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
