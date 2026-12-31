"""M353 stock Flat64 actual lexical/typed/hierarchy parity across storage.
Compare dense/packed-popcount plus exact incremental degree metadata on
same observed corpus/lexical/source inventory and cue. No native candidate,
no neural output generation; source and lexical revocation current checks.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .lexical_sense_authority import LexicalSenseAuthority
from .lexical_path_authority import LexicalPathAuthority
from .lexical_path_field import LexicalPathField
from .lexical_hierarchy_field import LexicalHierarchyField
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL
def same_hierarchy(x,y):
    if x is None or y is None:return x is y
    return (x.lexical_pin==y.lexical_pin and x.path_pin==y.path_pin and x.lexical==y.lexical and x.width==y.width and x.mode==y.mode and x.partial==y.partial and x.field_pin==y.field_pin and np.array_equal(x.field,y.field) and np.array_equal(x.self_field,y.self_field) and len(x.hierarchy)==len(y.hierarchy) and all(a.owner_pin==b.owner_pin and a.root==b.root and a.width==b.width and a.mode==b.mode and a.one_hop_limit==b.one_hop_limit and a.field_pin==b.field_pin and a.evidence==b.evidence and a.unresolved==b.unresolved and np.array_equal(a.field,b.field) for a,b in zip(x.hierarchy,y.hierarchy)))
def same_path(x,y):
    if x is None or y is None:return x is y
    return x.query==y.query and x.field_pin==y.field_pin and np.array_equal(x.field,y.field)
def run(core,seed,data):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;dense,key,keys,fixed=prepare(core,seed,data,transactional_index=True,advanced_paths=True);da=dense.paths.atlas;atlas=RelationAtlas(da.ids,tuple(da._roles),seed,da.width,packed=True,packed_popcount=True);assert da.pin==atlas.pin
    lex=LexicalSenseAuthority(dense.lexical.base,dense.lexical.composer,atlas,records,key);paths=TypedRelationComposition(atlas,sources,prepared_prefix=True,split_fallback=True,shard_fallback=True);packed=LexicalPathAuthority(lex,paths);assert dense.lexical.pin()==packed.lexical.pin() and dense.paths.pin()==packed.paths.pin()
    arms=(dense,packed);hf=[LexicalHierarchyField(a,incremental_degree=(i==1)) for i,a in enumerate(arms)];pf=[LexicalPathField(a) for a in arms];rng=np.random.default_rng(seed+353000);spec=[]
    for group in (sorted(i for i,s in membership.items() if len(s)==1),sorted(i for i,s in membership.items() if 2<=len(s)<=5)):
        for k in rng.permutation(len(group))[:24]:
            i=group[k];context=() if len(spec)%2==0 else tuple(key(vocab[int(j)]) for j in rng.choice(group,size=2,replace=False));spec.append((i,key(vocab[i]),context))
    def read_all():
        result=[];timing=[]
        for a,h,f in zip(arms,hf,pf):
            l=a.lexical.pin();p=a.paths.pin();t=time.perf_counter();rows=[]
            for i,c,ctx in spec:
                q=a.lexical.query(c,ctx,expected_pin=l);v=a.query(c,ctx,('hypernym','hypernym'),expected_lexical=l,expected_paths=p);x=f.read(c,ctx,('hypernym','hypernym'),expected_lexical=l,expected_paths=p);z=h.read(c,ctx,expected_lexical=l,expected_paths=p,width=256,mode='multi');w=h.read(c,ctx,expected_lexical=l,expected_paths=p,width=1024,mode='specific')
                for e in (z,w):
                    if e is not None:assert h.verify(e,c,ctx,expected_lexical=l,expected_paths=p)
                rows.append((q,v,x,z,w))
            result.append(rows);timing.append(time.perf_counter()-t)
        for x,y in zip(*result):assert x[:2]==y[:2] and same_path(x[2],y[2]) and same_hierarchy(x[3],y[3]) and same_hierarchy(x[4],y[4])
        return result,timing
    clock=int(core.chemistry.tick);before,t0=read_all();candidates=[x[0] for x in before[0] if x[0] is not None and x[0].hypotheses];sid=candidates[0].hypotheses[0][0];rec=next(r for r in records if r.synset==sid);old=[a.lexical.pin() for a in arms]
    for a,l in zip(arms,old):a.lexical.revoke(sid,expected_pin=l,expected_source=rec.digest())
    assert arms[0].lexical.pin()==arms[1].lexical.pin();after,t1=read_all()
    for a,l in zip(arms,old):assert all(a.lexical.query(c,ctx,expected_pin=l) is None for i,c,ctx in spec)
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,queries=len(spec),atlas_ids=len(da.ids),dense_bytes=da.key_storage_bytes,packed_bytes=atlas.key_storage_bytes,exact_pre=len(spec)*5,exact_post=len(spec)*5,stale_rejected=len(spec)*2,pre_covered=sum(x[3] is not None for x in before[0]),post_covered=sum(x[3] is not None for x in after[0]),pre_timing=t0,post_timing=t1)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);panels=[]
    for seed in (353101,353111,353121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='stock native Flat64 actual lexical, typed path, hierarchy dense/packed-popcount exact pre/post actual lexical source withdrawal, no physiological ticks or speech',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
