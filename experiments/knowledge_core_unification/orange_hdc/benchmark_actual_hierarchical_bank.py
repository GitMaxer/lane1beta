"""Archived exact native full W recovery and immutable packed score shadow."""
from pathlib import Path
import hashlib,json,sys,time
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from audit_exact_credit_replay import replay
from native_flat_scope import require,t_sha
from transition_base_scores import compact
from layered_projector import Layer,Private
from immutable_layered_projector import prepare_base,prepare_shared,score,unique_logical_bytes
def overlay(w,base):
    require(w.shape==base.shape==(516,50257),'full native shape')
    ids=torch.where((w.view(torch.int32)!=base.view(torch.int32)).any(0))[0].contiguous()
    return ids,w[:,ids].contiguous()
def run(archive,manifest,actual,assets):
 m=json.loads(manifest.read_text());e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed'])
 bundle,_=prepare(e,tuple(sorted(e.id_to_token)),archive,m['archive_sha'])
 try:initial=(bundle.columns/bundle.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
 finally:bundle.close()
 raw=actual.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored']and x['seed']==m['seed'],'completed matching native source');q=x['B_arms']['source_synaptic_bank'];src=hashlib.sha256(raw).hexdigest()
 base=compact(initial);b=t_sha(base);W=initial.clone();A=replay(W,x['A_lessons']);require(t_sha(W)==q['base_W'],'exact common A W')
 sc,sv=overlay(W,initial);sh=Layer.build(b,1,sc,sv);t=time.perf_counter();bh=prepare_base(base);base_prep=time.perf_counter()-t
 owner=object();old_digest=hashlib.sha256((src+'A').encode()).hexdigest();pr=Private.build(owner,'old',old_digest,sh,torch.empty(0,dtype=torch.int64),torch.empty(516,0))
 t=time.perf_counter();old=prepare_shared(bh,sh,pr,owner,'old',old_digest);op=time.perf_counter()-t
 out=[];banks=[old];pinfo=[]
 P=W.clone()
 for phase,ls in [('B1',q['lessons'][:len(x['B'])]),('B3',q['lessons'][len(x['B']):])]:
    steps=replay(P,ls);require(t_sha(P)==q['observed_score_crossover'][phase+'_W_pins']['new'],'exact actual private W pin')
    pc,pv=overlay(P,W);require(len(pc)==q['lessons'][len(x['B'])-1 if phase=='B1'else -1]['bank_write']['columns'],'exact physical private changed columns')
    digest=hashlib.sha256((src+phase).encode()).hexdigest();pr=Private.build(owner,phase,digest,sh,pc,pv)
    t=time.perf_counter();ph=prepare_shared(bh,sh,pr,owner,phase,digest);prep=time.perf_counter()-t;banks.append(ph)
    pinfo.append(dict(phase=phase,private_columns=len(pc),private_bytes=len(pc)*2072,prepare_s=prep,archived_updates=len(steps),snapshot_logical_bytes=ph.logical_bytes))
    for sid,z in q['evaluations'][phase].items():
      new=sid in x['B']+x['BH'];handle=ph if new else old;key=phase if new else 'old';dig=digest if new else old_digest;wt=P if new else W
      rec=(owner,key,dig,sh.generation,sh.sha)
      for r in z['rows']:
        if 'feature'not in r:continue
        f=torch.tensor(r['feature'],dtype=torch.float32);require(t_sha(f)==r['feature_sha'],'actual source feature')
        t=time.perf_counter();ref=f@wt;dense=time.perf_counter()-t;require(t_sha(ref)==r['scores_sha'],'exact actual original full native score receipt')
        t=time.perf_counter();got=score(handle,f,lambda:rec);hot=time.perf_counter()-t
        require(torch.equal(got.view(torch.int32),ref.view(torch.int32)),'actual immutable shared compact score exact')
        out.append(dict(phase=phase,source=sid,position=r['position'],new=new,eventful=r['eventful'],dense_s=dense,prepared_s=hot,exact=True,score_sha=r['scores_sha']))
 return dict(status='complete',actual_source_sha=src,initial_W=t_sha(initial),common_W=t_sha(W),common_A_updates=len(A),native_W_bytes=W.numel()*4,compact_base_bytes=base.numel()*4,shared_columns=len(sc),shared_overlay_bytes=len(sc)*2072,base_prep_s=base_prep,old_handle_prep_s=op,old_handle_bytes=old.logical_bytes,private=pinfo,logical_B1_pair_bytes=unique_logical_bytes(banks[:2]),logical_B3_pair_bytes=unique_logical_bytes([banks[0],banks[-1]]),logical_all_three_bytes=unique_logical_bytes(banks),rows=out,no_native_return=True,detached_simulated_source_receipt=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
