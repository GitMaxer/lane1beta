import argparse,copy,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_alias_common_hkb_p140.bridge import Reader
from ..purple_vsa2_alias_common_hkb_p140.native import CONTEXT,MISSING,CHANGE
from ..purple_vsa2_domain_alias_p139.native import ALIASES
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES
from ..purple_vsa2_compositional_source_p113.composition import Memory,Observation,point
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody
from ..hkb.relation_example import event
from ..hkb.example import vertex
from ..hkb.superposition import values
from ..hmce.vsa2_projector.role_orientation import ASSETS
from ..blue_distributed_tangent.gram_sham import compile_sham,interact
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair

SEEDS=(11789,11801)
def h(x):
    if x is None:return None
    if hasattr(x,'detach'):x=x.detach().cpu().contiguous().numpy()
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def run(core,seed,torch):
    loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=True;loop.mesh_synapse_updates_enabled=True;core.online_learning_enabled=False;core.external_online_learning_allowed=False
    train_ticks=0
    for i in range(1,9):
        pairs=[TokenizedDialogPair('p246-old-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(OLD)]
        start=int(core.chemistry.tick);core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');train_ticks+=int(core.chemistry.tick)-start
    old=dict(old=test_rows(core,OLD,torch),held=test_rows(core,OLD_HELD,torch));evalticks=sum(q['teacher']['physical_ticks']+q['free_physical_ticks'] for rows in old.values() for q in rows);assert len(loop.token_ids)==50257
    G,L,D,S,M,J,A=fixture(core);N=Memory()
    for i,b in enumerate(('Mila','Hector')):
        _,v,s,sh=capture(core,'Talia',b,'met','.');x,y=s[0];N=N.write(Observation(sh,f'identity-{i}','predicate',tuple(point(t) for t in v[x:y]),'actor'),expected_digest=N.digest)
    model=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,model.pin)
    senses=tuple(sorted({x[3] for x in ALIASES}));registry=Registry('sense-coords','semantic-rel',(CONTEXT,),senses);sch=registry.digest();ids=['actor','replacement']+[f'target-{s}-{ctx}' for s in senses for ctx in SCOPES]
    owner=ExperienceCore(KnowledgeBody('source-sense',ids,{registry.family:('agent','patient')}),'source-sense',scope='plain')
    def packet(s,ctx,g,rev=0,changed=False):
        i=senses.index(s);c=tuple(SCOPES).index(ctx);offset=int(changed)
        return event('fact-'+s+'-'+ctx,'group-'+s+'-'+ctx+'-'+str(g),'actor',registry.family,'replacement' if changed else 'target-'+s+'-'+ctx,partition='fit',revision=rev,scope=ctx,context=registry.coordinate(CONTEXT,s,expected_schema=sch),time=0,after={'trend':vertex((i+c+offset)%3)},after_levels={'trend':i+c})
    owner.revise(tuple(packet(s,ctx,g) for s in senses for ctx in SCOPES if (s,ctx)!=MISSING for g in (0,1)),expected_digest=owner.digest())
    def compile_reader():return Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=sch)
    # Authored frozen source panel, independent from HKB evidence groups.
    queries=[]
    for group,key,variants in [('affected',CHANGE,[(0,0),(0,1),(1,0),(1,1)]),('protected',('call-name','plain'),[(0,1),(1,0)]),('unknown',MISSING,[(0,1),(1,0)])]:
        sense,ctx=key;surface,canonical,domain,_,_=next(r for r in ALIASES if r[3]==sense)
        for passive,alias in variants:
            a,b=('Witness','Talia') if passive else ('Talia','Witness');verb=surface if alias else canonical;mid='was '+verb+' by' if passive else verb
            c=capture(core,a,b,mid,DOMAINS[domain][1]+SCOPES[ctx]);q=core.compute_stimulus_vec64(core.encode_text(c[0])).detach().float().cpu().contiguous().numpy().reshape(64).astype(float);queries.append((group,ctx,c,q))
    def read(reader,query):
        group,ctx,c,q=query;_,v,s,sh=c;rec=ContextReceipt.from_observation(ctx,sh,v,s);loc=LocationReceipt.from_observation(ctx,CONTEXT,0,sh,v,s)
        out=reader.read(owner,registry,G,L,D,S,J,model,N,v,s,rec,loc,expected_source=sh,expected_pins=pins,expected_names=N.digest)
        assert not out.execution_permitted
        if out.status!='observed_in_scope':assert out.field is None;return out.status,None
        m=reader.m256;status,f=m.recover(out.key);assert status=='recovered' and np.allclose(values(f),np.asarray(out.field),atol=1e-8,rtol=0)
        slot=next(s for p in m.pages for s in p.slots if s.key==out.key);v=slot.columns(m.width,m.seed)@values(f);assert v.shape==(256,)
        return out.status,v
    R=np.random.default_rng(seed+7741).normal(size=(256,64));rot,rank,dim=compile_sham(np.stack([q for *_,q in queries]),seed+7743)
    def read_all(reader):return [read(reader,q) for q in queries]
    oldreader=compile_reader();stages={'before':read_all(oldreader)}
    s,ctx=CHANGE;owner.revise((packet(s,ctx,0,1,True),),expected_digest=owner.digest());stages['stale']=read_all(oldreader);stages['conflict']=read_all(compile_reader())
    owner.revise((packet(s,ctx,1,1,True),),expected_digest=owner.digest());stages['revision']=read_all(compile_reader())
    owner.revise(tuple(packet(s,ctx,g,2,False) for g in (0,1)),expected_digest=owner.digest());stages['reversal']=read_all(compile_reader())
    cues={}
    for name,panel in stages.items():
        cues[name]=[]
        for (_,_,_,q),(status,v) in zip(queries,panel):
            if v is None:cues[name].append((q,q));continue
            code=v@R;cues[name].append((interact(q,code,.35),interact(q,rot@code,.35)))
    bound=np.stack([x[0] for name,z in cues.items() for x in z]);sham=np.stack([x[1] for name,z in cues.items() for x in z]);assert np.max(abs(bound@bound.T-sham@sham.T))<1e-8
    for i,(group,_,_,q) in enumerate(queries):
        a,b,c=(stages[j][i] for j in ('before','revision','reversal'))
        assert stages['stale'][i][0]=='stale_owner'
        if group=='unknown':assert all(x[i][1] is None for x in stages.values())
        elif group=='protected':assert np.array_equal(a[1],b[1]) and np.array_equal(a[1],c[1])
        else:assert a[0]==b[0]==c[0]=='observed_in_scope' and stages['conflict'][i][1] is None and not np.array_equal(a[1],b[1]) and np.array_equal(a[1],c[1])
        assert all(np.isclose(np.linalg.norm(x),np.linalg.norm(q),atol=1e-8) for z in cues.values() for x in z[i])
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
    def observe(x):
        nonlocal ticks
        restore();loop=core.spiking_language_loop;core.life.training_active=True;observations=[]
        q=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype)
        for onset,target in [(True,core.encode_text('white')[0]),(False,core.eos_token_id)]:
            frames=[]
            for _ in range(4):out=core._single_tick_cortical_step(q,hippocampal_learning_override=False);frames.extend(out.zone_event_frames)
            tickids=[int(f.tick_id) for f in frames];assert len(tickids)==4 and all(b==a+1 for a,b in zip(tickids,tickids[1:]));ticks+=4
            z=copy.copy(out);z.zone_event_frames=tuple(frames);z.language_onset=onset
            frame_receipts=[]
            for f in frames:
                src=f.mesh_final_source;sp=f.spikes_by_zone;zone_active=sp.reshape(sp.shape[0],-1).ne(0).any(1);live=torch.zeros_like(src,dtype=torch.bool)
                for k,act in enumerate(zone_active):
                    if bool(act):live|=(src==k)
                live&=f.mesh_activity.ne(0);mask=torch.where(live,src,torch.full_like(src,-1));frame_receipts.append(dict(tick=int(f.tick_id),source=h(mask),raw_final=h(src),active_route=list(map(int,f.active_zone_ids)),zones=[int(k) for k in torch.unique(mask[mask>=0]).tolist()],n=int(live.sum()),raster=h(sp),activity=h(f.mesh_activity*live.to(f.mesh_activity.dtype)),zonal_elig=h(f.mesh_zonal_eligibility),recurrent_elig=h(f.mesh_recurrent_eligibility)))
            W=loop.w_projector;E=loop.mesh_vector_encoder;T=loop.temporal_encoder;bW=W.detach().clone();bE=E.detach().clone();bT=T.detach().clone()
            logits=loop.predict(z,loop.token_ids);j=loop.token_to_col[target];eos=loop.token_to_col[core.eos_token_id];feat=h(loop.last_features);available=bool(loop.last_spike_nonzero);top=int(logits.argmax())
            l=loop.learn(z,target,loop.token_ids,task_modulation=core._language_learning_gain(),modulators=core.modulator_bundle());assert bool(l.get('updated'))==available
            de=E-bE;dt=T-bT;dw=W-bW
            if not available:assert not de.any() and not dt.any() and not dw.any()
            observations.append(dict(onset=onset,frames=frame_receipts,event=available,update=bool(l.get('updated')),feature=feat,logits=h(logits),top=int(loop.token_ids[top]) if available else None,target_rank=1+int((logits>logits[j]).sum()) if available else None,eos_rank=1+int((logits>logits[eos]).sum()) if available else None,E=h(de),T=h(dt),W=h(dw),norms=[float(de.norm()),float(dt.norm()),float(dw.norm())],mesh_update=l.get('mesh_update_norm')))
        core.life.training_active=False
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(clocks[0]+8,clocks[1]+8)
        return observations
    results=[];metrics=dict(affected=0,matched_support=0,changed_support=0,both_eventless=0,both_eventful=0,bound_feature_changed=0,bound_E_changed=0,bound_T_changed=0,strict_joint=0,sham_feature_changed=0,sham_E_changed=0,sham_T_changed=0)
    for i,(group,ctx,c,q) in enumerate(queries):
        # Cache only identical FP32 input after fresh actual baseline & one exact repeat.
        cache={};rows={}
        def evaluate(x):
            key=h(np.asarray(x,dtype='<f4'))
            if key not in cache:cache[key]=observe(x)
            return cache[key]
        rows['stock']=observe(q);assert observe(q)==rows['stock'];cache[h(np.asarray(q,dtype='<f4'))]=rows['stock']
        for name,z in cues.items():
            rows[name]={m:(observe(z[i][k]) if name=='reversal' or (name=='stale' and k==0) else evaluate(z[i][k])) for k,m in enumerate(('bound','sham'))}
            if name=='stale' or group=='unknown' or (name=='conflict' and group=='affected'):assert all(v==rows['stock'] for v in rows[name].values())
        for m in ('bound','sham'):
            assert rows['before'][m]==rows['reversal'][m]
            if group=='protected':assert rows['before'][m]==rows['revision'][m]
            if group=='affected':
                for a,b in zip(rows['before'][m],rows['revision'][m]):
                    if m=='bound':
                        metrics['affected']+=1
                        if not a['event'] and not b['event']:metrics['both_eventless']+=1
                        if a['event'] and b['event']:metrics['both_eventful']+=1
                        match=sum(x['tick']==y['tick'] and x['active_route']==y['active_route'] and x['zones']==y['zones'] and bool(x['zones']) for x,y in zip(a['frames'],b['frames']));union=sum(bool(x['zones'] or y['zones']) for x,y in zip(a['frames'],b['frames']))
                        strict=bool(match>=2 and union>0 and match/union>=.5);metrics['matched_support']+=strict;metrics['changed_support']+=bool(match!=union);metrics['strict_joint']+=bool(strict and a['event'] and b['event'] and a['feature']!=b['feature'] and a['E']!=b['E'] and a['T']!=b['T'])
                    for key in ('feature','E','T'):metrics[m+'_'+key+'_changed']+=a[key]!=b[key]
        results.append(dict(group=group,source=c[3],ctx=ctx,statuses={k:v[i][0] for k,v in stages.items()},rows=rows));print(seed,i,group,ticks,metrics,flush=True)
    restore();return dict(seed=seed,training_ticks=train_ticks,evaluation_ticks=evalticks,physical_fork_ticks=ticks,owner_pin=pin,source_pins=pins,old_scores={k:sum(r['free_correct'] for r in v) for k,v in old.items()},gram_error=float(np.max(abs(bound@bound.T-sham@sham.T))),metrics=metrics,rows=results,gate=metrics['strict_joint']>0)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P246_b_revision_native_credit',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
