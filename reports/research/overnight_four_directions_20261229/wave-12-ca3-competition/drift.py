"""Actual native joint source transport drift + detached stable reference lane."""
import argparse,copy,hashlib,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.app.data import TokenizedDialogPair
from ziwago.cognition.language.query_preparation import build_ordered_residual
from ziwago.organism.trainer_handoff import runtime_source_sha256
from probe import clock,sha,vals,fixture,wt,PIN,ASSETS
from competition import bipolar,pre_score,score,build,retrieve,noisy
from local_rules import storkey,variant

def local(h,relay,ach,ado,theta):
    # Recreate actual native pre-recurrent coordinate with frozen native geometry,
    # no local tick, no learning/usage updates.
    x=relay.unsqueeze(0) if relay.dim()==1 else relay
    ec=h.encode_ec(x,ach=ach)
    enc=.5*(1+theta)*(.5+.5*max(0.,min(1.,ach)))*max(.25,1-.75*ado)
    e=ec*(.6+.4*enc);dg=h.dg_code(e,track_usage=False)
    cue=torch.relu(h.dg_to_ca3_sparse(dg))*(.5+.5*float(torch.clamp(torch.tensor(ach),0.,1.)))
    return dict(ec=ec,dg=dg,cue=cue)
def reference(c,h,txt,kind):
    ids=c.encode_text(txt);raw=c.compute_stimulus_vec64(ids)
    if kind=='ordered':
        q,_=build_ordered_residual(c,txt,raw,token_ids=ids)
    else:q=raw
    return q,local(h,q,.5,0.,0.)
def capture(o):
    c=o.core_organism;h=c.life.hippo.episodic
    frames=[];relay=[];rec=[]
    orig_tick=c.life.tick;orig_h=c.life.hippo.tick;orig_r=h.ca3_retrieve
    def rt(x,*args,**kwargs):
        out=orig_r(x,*args,**kwargs)
        rec.append(dict(cue=vals(x),cue_sha=sha(x),out=vals(out),out_sha=sha(out),ach=float(h._ach),ado=float(h.adenosine),theta=float(h.theta_osc()),tick=h.tick_n))
        return out
    def ht(x,*args,**kwargs):
        relay.append(dict(values=vals(x),sha=sha(x),ach=float(kwargs['ach']),ado=float(kwargs['adenosine'])))
        return orig_h(x,*args,**kwargs)
    def tick(owner,x,*args,**kwargs):
        before=clock(c);n0=len(rec);m0=len(relay)
        out=orig_tick(owner,x,*args,**kwargs);after=clock(c)
        assert after==before+1 and len(rec)==n0+1 and len(relay)==m0+1
        p=c.life._last_hippo.hippo
        assert relay[-1]['ach']==rec[-1]['ach'] and relay[-1]['ado']==rec[-1]['ado'] and rec[-1]['out_sha']==sha(p.ca3)
        f=out.zone_event_frames[0]
        assert int(f.tick_id)==after and torch.equal(c.life.action_context,x)
        # Native four-shard scoring on the actual observed state: read-only
        # direct diagnostic, not claimed as theta-gated live invocation.
        codes=h.modality_codes(p.ec,p.dg,p.ca3,context=h._context_ema)
        direct=h.vsa_dht.retrieve_multiprobe(codes,ca1_mismatch=float(p.mismatch),top_k=5)
        frames.append(dict(tick=after,physical_input=vals(x),input_sha=sha(x),relay=relay[-1],ca3=rec[-1],
                           ec=vals(p.ec),ec_sha=sha(p.ec),dg=vals(p.dg),dg_sha=sha(p.dg),
                           context_sha=sha(h._context_ema),mismatch=float(p.mismatch),live_recalled=list(c.life._last_hippo.recalled_episode_ids),
                           direct_dht=direct,codes=[list(v) for v in codes],mesh_sha=sha(f.mesh_activity)))
        return out
    h.ca3_retrieve=rt;c.life.hippo.tick=ht;c.life.tick=tick
    def restore():
        h.ca3_retrieve=orig_r;c.life.hippo.tick=orig_h;c.life.tick=orig_tick
    return frames,restore
def train(a,seed,group):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;h=c.life.hippo.episodic
    rows,unknown=fixture(group);data=[];reference_rows={'raw':[],'ordered':[]}
    geometry0={k:sha(getattr(h,k)) for k in ('w_in_ec','w_ec_dg','w_dg_ca3','dg_thresh','grid_phase','grid_freq')}
    for i,(fam,p,r) in enumerate(rows):
        frame,restore=capture(o);orig_p=c._prepare_language_query;pre=[];before=clock(c);sll=int(c.spiking_language_loop.total_updates)
        qrefs={name:reference(c,h,p,name) for name in reference_rows}
        def prep(*args,**kwargs):
            n=len(frame);out=orig_p(*args,**kwargs);pre.append(dict(frames=copy.deepcopy(frame[n:]),q=vals(c._decoder_query(out[0],out[1])),q_sha=sha(c._decoder_query(out[0],out[1]))));return out
        c._prepare_language_query=prep
        try:
            pair=TokenizedDialogPair('wave12-'+fam,c.encode_text(p),c.encode_text(r));result=o.train_wave_with_neuromodulator_reward([pair],i+1,training_modules='joint',query_preparation_mode='consistent')
        finally:c._prepare_language_query=orig_p;restore()
        assert len(pre)==1 and len(pre[0]['frames'])==2 and len(frame)==clock(c)-before
        status=result['pair_training_statuses'][0]
        assert status['module_updates']['hippocampus']==1
        ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];idx=len(h.episodes)-1
        assert h.check_language_owner_addresses([(idx,ep,eid)])[idx]
        last=pre[0]['frames'][-1]
        assert [sha(x) for x in (*ep[:3],ep[5]['query_context'])]==[last['ec_sha'],last['dg_sha'],last['ca3']['out_sha'],last['context_sha']]
        assert pre[0]['q_sha']==pre[0]['frames'][0]['input_sha']
        for name,(q,ref) in qrefs.items():
            reference_rows[name].append(ref['cue'].clone())
        data.append(dict(i=i,prompt=p,answer=r,family=fam,before=before,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-sll,
                         status=status['training_status'],module_updates=status['module_updates'],eid=eid,pair_id=status['pair_id'],
                         frames=pre[0]['frames'],q_sha=pre[0]['q_sha'],
                         references={name:dict(q_sha=sha(q),ec=sha(ref['ec']),dg=sha(ref['dg']),cue=vals(ref['cue']),cue_sha=sha(ref['cue'])) for name,(q,ref) in qrefs.items()}))
        print('drift train',seed,i,clock(c),flush=True)
    geometry1={k:sha(getattr(h,k)) for k in geometry0};assert geometry0==geometry1
    return o,data,reference_rows,unknown,geometry1

def generation(o,txt):
    c=o.core_organism
    frame,restore=capture(o);orig=c._prepare_language_query;pre=[];start=clock(c)
    def prep(*args,**kwargs):
        n=len(frame);out=orig(*args,**kwargs);pre.append(dict(frames=copy.deepcopy(frame[n:]),q_sha=sha(c._decoder_query(out[0],out[1]))));return out
    c._prepare_language_query=prep
    try:r=o.generate_response(txt,max_tokens=1,query_preparation_mode='consistent')
    finally:c._prepare_language_query=orig;restore()
    assert len(pre)==1 and len(pre[0]['frames'])==2 and len(frame)==clock(c)-start
    return dict(before=start,after=clock(c),ticks=clock(c)-start,prep=pre[0],decoder=r.get('selected_decoder_decision_token_ids',[]))

def replay(o,txt,prior):
    c=o.core_organism;frame,restore=capture(o);start=clock(c)
    try:
        # Same native physical two-tick sequence, old q only as a diagnostic oracle.
        c.moe_cortex.release_fast_spike_adaptation()
        q=torch.tensor(prior['frames'][0]['physical_input'])
        concepts=c._language_concept_labels(c.encode_text(txt))
        c._prepare_language_sequence(q,[q],fast=True,concepts=concepts,hippocampal_learning_override=False)
    finally:restore()
    assert len(frame)==2 and len(frame)==clock(c)-start
    assert [r['input_sha'] for r in frame]==[r['input_sha'] for r in prior['frames']]
    return dict(before=start,after=clock(c),ticks=clock(c)-start,frames=frame)
def run(a,seed,group):
    o,data,ref_rows,unknown,geometry=train(a,seed,group);c=o.core_organism;h=c.life.hippo.episodic
    training_ticks=clock(c);sll=int(c.spiking_language_loop.total_updates);weights=wt(h)
    # Real owner anchors: both preparatory positions measured separately.
    anchors=[bipolar(torch.tensor([r['frames'][i]['ca3']['cue'] for r in data])) for i in (0,1)]
    refs={}
    for name,xx in ref_rows.items():
        x=torch.stack(xx);b=build(h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc,x,x,[r['prompt'] for r in data])
        refs[name]=(x,b,variant(b,w=storkey(x)))
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
    c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    rows=[];labels=[d['prompt'] for d in data]
    for i,txt in enumerate(labels+[p for _,p in unknown]):
        owner=i if i<len(data) else None
        with c.evaluation_context():native=generation(o,txt)
        assert clock(c)==training_ticks and wt(h)==weights
        row=dict(index=i,source=txt,owner=owner,native=native,local=[],reference={})
        if owner is not None:
            prior=data[owner]
            with c.evaluation_context():old=replay(o,txt,prior)
            assert clock(c)==training_ticks and wt(h)==weights
            row['old_physical_replay']=old
            for stage in (0,1):
                oldf=prior['frames'][stage];now=native['prep']['frames'][stage];repf=old['frames'][stage]
                z=oldf['ca3'];x=torch.tensor(oldf['relay']['values']);y=torch.tensor(now['relay']['values'])
                orig=local(h,x,z['ach'],z['ado'],z['theta'])
                orig_nowchem=local(h,x,now['ca3']['ach'],now['ca3']['ado'],now['ca3']['theta'])
                now_origchem=local(h,y,z['ach'],z['ado'],z['theta'])
                now_same=local(h,y,now['ca3']['ach'],now['ca3']['ado'],now['ca3']['theta'])
                # Native floating multiplication and theta gate are exact parity here.
                assert sha(orig['cue'])==oldf['ca3']['cue_sha'] and sha(orig['ec'])==oldf['ec_sha'] and sha(orig['dg'])==oldf['dg_sha']
                assert sha(now_same['cue'])==now['ca3']['cue_sha'], (seed,i,stage,sha(now_same['ec'])==now['ec_sha'],sha(now_same['dg'])==now['dg_sha'],float((now_same['cue'].flatten()-torch.tensor(now['ca3']['cue'])).abs().max()))
                row['local'].append(dict(stage=stage,original_relay_reproduced=True,physical_same=oldf['input_sha']==now['input_sha'],
                    raw_input_cos=float(torch.nn.functional.cosine_similarity(torch.tensor(oldf['physical_input']),torch.tensor(now['physical_input']),dim=0)),
                    relay_cos=float(torch.nn.functional.cosine_similarity(x,y,dim=0)),relay_same=oldf['relay']['sha']==now['relay']['sha'],
                    dg_same=oldf['dg_sha']==now['dg_sha'],
                    pre_native=pre_score(torch.tensor(now['ca3']['cue']).unsqueeze(0),anchors[stage],owner),
                    pre_old_physical=pre_score(torch.tensor(repf['ca3']['cue']).unsqueeze(0),anchors[stage],owner),
                    pre_old_relay_nowchem=pre_score(orig_nowchem['cue'],anchors[stage],owner),
                    pre_now_relay_oldchem=pre_score(now_origchem['cue'],anchors[stage],owner),
                    old_relay_new_chem_exact=sha(orig_nowchem['cue'])==oldf['ca3']['cue_sha'],
                    old_physical_replay_relay_equal=repf['relay']['sha']==oldf['relay']['sha']))
        for name,(x,b,localb) in refs.items():
            q,ref=reference(c,h,txt,name)
            if owner is not None:assert sha(ref['cue'])==data[owner]['references'][name]['cue_sha']
            variants={}
            for noise in (0.,.20):
                v=noisy(ref['cue'],noise,seed*10000+i);st,_m,_=retrieve(localb,v,6,'source_proj')
                pr,_m,_=retrieve(b,v,6,'source_proj')
                variants[str(noise)]=dict(pre=pre_score(v,b.anchors,owner),storkey=score(st,b.anchors,owner),projector=score(pr,b.anchors,owner))
            row['reference'][name]=dict(cue_sha=sha(ref['cue']),q_sha=sha(q),dg_sha=sha(ref['dg']),metrics=variants)
        rows.append(row);print('drift query',seed,i,flush=True)
    assert int(c.spiking_language_loop.total_updates)==sll and wt(h)==weights
    return dict(seed=seed,group=group,training=data,training_ticks=training_ticks,sll=sll,geometry=geometry,rows=rows,
                physical_ticks=training_ticks+sum(q['native']['ticks']+q.get('old_physical_replay',{}).get('ticks',0) for q in rows),
                reference_unique={k:len(torch.unique(b.anchors,dim=0)) for k,(_,b,_) in refs.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for seed,group in ((135,'base'),(137,'heldout')):
        d=run(a,seed,group);(a.dir/f'drift_{seed}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=d),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
