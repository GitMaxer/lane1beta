"""M356 exact observed lexical revision under flat vs Merkle source pin.
Distinct explicit pin formats, same current lexical membership evidence,
hierarchy fields and controlled actual source mutation. Fresh Merkle oracle
after each transaction; no cross-format receipt admission.
"""
import argparse,json,random,time
from pathlib import Path
from dataclasses import replace
from hashlib import sha256
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .lexical_sense_authority import LexicalSenseAuthority,SenseRecord
from .lexical_merkle_index import LexicalMerkleIndex,record_leaf,tombstone_leaf
from .lexical_path_authority import LexicalPathAuthority
from .lexical_hierarchy_field import LexicalHierarchyField
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL
def run(core,seed,data):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;full,key,keys,fixed=prepare(core,seed,data,transactional_index=True,advanced_paths=True);a=full.lexical;p=full.paths.pin();rng=np.random.default_rng(seed+356000);chosen=[];used=set()
    candidates=[r for r in records if len(r.members)>=2]
    for j in rng.permutation(len(candidates)):
        r=candidates[j]
        if used.intersection(r.members):continue
        rows=[]
        for i in r.members:
            c=key(vocab[i]);q=a.query(c,(),expected_pin=a.pin())
            if q is not None and q.membership_receipt is not None and q.lexical_receipt.row==i and any(v[0]==r.synset for v in q.hypotheses):rows.append((i,c))
        if len(rows)<2:continue
        chosen.append((r,rows[:2]));used.update(r.members)
        if len(chosen)>=6:break
    if len(chosen)<6:return dict(seed=seed,qualified=False,cases=len(chosen))
    withheld={r.synset for r,_ in chosen};inventory=[r for r in records if r.synset not in withheld];owners=[];build=[]
    for mode in (False,True):
        t=time.perf_counter();owners.append(LexicalSenseAuthority(a.base,a.composer,a.atlas,inventory,key,merkle_pin=mode));build.append(time.perf_counter()-t)
    ff=[LexicalHierarchyField(LexicalPathAuthority(o,full.paths),incremental_degree=True) for o in owners];steps=[];clock=int(core.chemistry.tick)
    for r,rows in chosen:
        (i,c),(j,d)=rows;raw=sha256(repr(('controlled-membership-subset-v1',r.raw_pin,r.synset,(i,))).encode()).hexdigest();partial=SenseRecord.observe(r.synset,raw,[i],r.gloss_words)
        for action in ('admit','replace','revoke'):
            pins=[o.pin() for o in owners];times=[0.,0.]
            # Alternate execution order to avoid systematic CPU-order bias.
            order=(0,1) if len(steps)%2==0 else (1,0)
            for k in order:
                o=owners[k];start=time.perf_counter()
                if action=='admit':o.admit_source(partial,expected_pin=pins[k])
                elif action=='replace':o.replace_source(r,expected_pin=pins[k],expected_source=partial.digest())
                else:o.revoke(r.synset,expected_pin=pins[k],expected_source=r.digest())
                times[k]=time.perf_counter()-start
            assert owners[0].pin()!=owners[1].pin() and owners[0]._records==owners[1]._records and owners[0]._retired==owners[1]._retired
            m=owners[1];entries=[(m.atlas.index[s],record_leaf(s,v.digest())) for s,v in m._records.items()]+[(m.atlas.index[s],tombstone_leaf(s)) for s in m._retired];oracle=LexicalMerkleIndex(len(m.atlas.ids),entries);assert oracle.root==m._merkle.root
            exact=fields=0
            for cue in (c,d):
                assert all(o.query(cue,(),expected_pin=old) is None for o,old in zip(owners,pins))
                x,y=[o.query(cue,(),expected_pin=o.pin()) for o in owners];assert (x is None and y is None) or (x is not None and y is not None and replace(x,pin=y.pin)==y);exact+=1
                u,v=[f.read(cue,(),expected_lexical=o.pin(),expected_paths=p,width=1024,mode='specific') for f,o in zip(ff,owners)]
                assert (u is None and v is None) or (u is not None and v is not None and u.field_pin==v.field_pin and np.array_equal(u.field,v.field) and np.array_equal(u.self_field,v.self_field) and len(u.hierarchy)==len(v.hierarchy) and all(aa.evidence==bb.evidence and aa.field_pin==bb.field_pin for aa,bb in zip(u.hierarchy,v.hierarchy)));fields+=1
            assert owners[0].query(c,(),expected_pin=owners[1].pin()) is None and owners[1].query(c,(),expected_pin=owners[0].pin()) is None
            steps.append(dict(action=action,flat_seconds=times[0],merkle_seconds=times[1],root_fresh_exact=True,memberships_exact=exact,fields_exact=fields,stale_rejections=6,merkle_nodes=m._merkle.node_count))
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,qualified=True,records=len(records),build_seconds=build,steps=steps)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);panels=[]
    for seed in (356101,356111,356121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data);panels.append(x);print(seed,x,flush=True)
        finally:core.close()
        report=dict(scope='explicit distinct Merkle lexical source pin vs original flat pin, actual stock cue source mutation and exact independent rebuild, no external auth or native event',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
