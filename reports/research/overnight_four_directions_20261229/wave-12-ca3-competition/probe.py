"""Actual joint training and native public read; frozen physical write replay."""
import argparse,copy,hashlib,json,random,subprocess
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from competition import *
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def clock(c):
    x=[int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick),int(c.moe_cortex.synaptic_mesh.total_steps)]
    assert len(set(x))==1;return x[0]
def sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def vals(x):return x.detach().cpu().flatten().float().tolist()
def wt(h):return {k:sha(getattr(h,k)) for k in ('w_ca3','w_ca3_seq','w_ca3_assoc','w_ec_dg','w_dg_ca3','dg_usage')}
def fixture(group):
    if group=='base':
        from fixtures import training,cases
    else:
        from heldout import training,cases
    train=training()
    # Independent unknowns are not target IDs or expected binders.
    unknown=[(fam,p) for fam,kind,p,_ in cases() if kind=='unknown']
    assert len({p for _,p,_ in train})==len(train)
    assert all(p not in {q for _,q,_ in train} for _,p in unknown)
    return train,unknown
def train(a,seed,group):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;h=c.life.hippo.episodic
    base=wt(h);shadow=h.w_ca3.clone();shadow_seq=h.w_ca3_seq.clone()
    original_retrieve=h.ca3_retrieve;original_write=h.ca3_store;original_prep=c._prepare_language_query;original_token=c._language_token_components;original_store=h.store_episode
    records=[];writes=[];admissions=[];phase={'name':'other','pos':None,'pair':-1}
    source=[];labels=[]
    def capture(x,*args,**kwargs):
        out=original_retrieve(x,*args,**kwargs);records.append(dict(pair=phase['pair'],phase=phase['name'],pos=phase['pos'],tick=h.tick_n,
             cue=vals(x),cue_sha=sha(x),out=vals(out),out_sha=sha(out),n_stored_before=h.n_stored,metric=dict(h.last_ca3_metrics)))
        return out
    def write(x):
        nonlocal shadow,shadow_seq
        n=h.n_stored;prev=None if h._prev_ca3_act is None else h._prev_ca3_act.clone()
        before=sha(h.w_ca3);assert sha(shadow)==before and sha(shadow_seq)==sha(h.w_ca3_seq)
        original_write(x)
        if h.n_stored==n+1:
            xi=h._binarize(x);dw=torch.outer(xi,xi)/h.cfg.n_ca3;dw.fill_diagonal_(0)
            if n>=h.capacity:shadow.mul_(h.capacity/(h.capacity+1.))
            shadow+=dw;shadow.clamp_(-1.,1.)
            p=x.mean(0) if x.dim()==2 else x
            cur=(p>=p.mean()).float()
            if prev is not None:
                dwseq=(torch.outer(cur,prev)-.30*torch.outer(prev,cur))/max(1.,float(cur.sum()));dwseq.fill_diagonal_(0)
                shadow_seq=(.995*shadow_seq+max(h.cfg.eta_ca3*12.,.12)*dwseq).clamp(-1.,1.)
            assert sha(shadow)==sha(h.w_ca3) and sha(shadow_seq)==sha(h.w_ca3_seq)
            assert records[-1]['tick']==h.tick_n and records[-1]['cue_sha']==sha(x)
            writes.append(dict(pair=phase['pair'],phase=phase['name'],pos=phase['pos'],tick=h.tick_n,n=n,
                               cue=vals(x),cue_sha=sha(x),code=vals(xi),prev=None if prev is None else vals(prev),
                               native_w_sha=sha(h.w_ca3),native_seq_sha=sha(h.w_ca3_seq)))
        else:assert h.n_stored==n and sha(shadow)==sha(h.w_ca3) and sha(shadow_seq)==sha(h.w_ca3_seq)
    prep_info={}
    def prep(*args,**kwargs):
        phase.update(name='source',pos=None);b=clock(c);n0=len(records)
        r=original_prep(*args,**kwargs);a=clock(c)
        assert len(records)-n0==a-b and a>b
        p=c.life._last_hippo.hippo
        assert records[-1]['out_sha']==sha(p.ca3)
        prep_info.update(tick=h.tick_n,clock=a,cue=records[-1]['cue'],cue_sha=records[-1]['cue_sha'],out_sha=sha(p.ca3),
                         ec=sha(p.ec),dg=sha(p.dg),context=sha(h._context_ema),resolved=sha(c._decoder_query(r[0],r[1])),source_text=args[0])
        phase.update(name='other',pos=None);return r
    def token(*args,**kwargs):
        phase.update(name='motor',pos=int(args[2]));b=clock(c);n0=len(records)
        r=original_token(*args,**kwargs)
        assert len(records)-n0==clock(c)-b
        phase.update(name='other',pos=None);return r
    owner_event=[]
    def store(ec,dg,ca3,*args,**kwargs):
        payload=kwargs.get('language_payload');ctx=kwargs.get('context')
        if payload is not None:
            assert sha(ec)==prep_info['ec'] and sha(dg)==prep_info['dg'] and sha(ca3)==prep_info['out_sha'] and sha(ctx)==prep_info['context']
        ok=original_store(ec,dg,ca3,*args,**kwargs)
        if payload is not None:
            row=dict(accepted=bool(ok),terminal_clock=clock(c),onset_clock=prep_info['clock'],onset_hashes=[sha(v) for v in (ec,dg,ca3,ctx)],native_receipt=copy.deepcopy(payload['learning_receipt']))
            if ok:
                ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];idx=len(h.episodes)-1
                assert h.check_language_owner_addresses([(idx,ep,eid)])[idx]
                assert [sha(v) for v in (*ep[:3],ep[5]['query_context'])]==row['onset_hashes']
                row['eid']=eid;row['index']=idx
            owner_event.append(row)
        return ok
    h.ca3_retrieve=capture;h.ca3_store=write;c._prepare_language_query=prep;c._language_token_components=token;h.store_episode=store
    rows,unknown=fixture(group)
    try:
        for i,(fam,p,r) in enumerate(rows):
            phase.update(pair=i,name='other',pos=None);prep_info.clear();owner_event.clear()
            pair=TokenizedDialogPair('wave12-'+fam,c.encode_text(p),c.encode_text(r))
            before=clock(c);sll=int(c.spiking_language_loop.total_updates);n0=len(writes)
            result=o.train_wave_with_neuromodulator_reward([pair],i+1,training_modules='joint',query_preparation_mode='consistent')
            st=result['pair_training_statuses'][0]
            assert len(owner_event)==1 and prep_info and len(records)==clock(c)
            ev=owner_event[0];accepted=ev['accepted']
            assert accepted==bool(st['module_updates']['hippocampus'])
            src_w=[x for x in writes[n0:] if x['phase']=='source' and x['tick']==prep_info['tick']]
            assert len(src_w)==1 and src_w[0]['cue_sha']==prep_info['cue_sha']
            if accepted:
                labels.append(p);source.append(torch.tensor(src_w[0]['cue']).unsqueeze(0))
            admissions.append(dict(i=i,prompt=p,answer=r,family=fam,before=before,after=clock(c),pair_id=st['pair_id'],
                               status=st['training_status'],module_updates=st['module_updates'],sll=int(c.spiking_language_loop.total_updates)-sll,
                               source=copy.deepcopy(prep_info),event=copy.deepcopy(ev),local_writes=len(writes)-n0))
            print('train',seed,i,clock(c),h.n_stored,accepted,flush=True)
    finally:
        h.ca3_retrieve=original_retrieve;h.ca3_store=original_write;c._prepare_language_query=original_prep;c._language_token_components=original_token;h.store_episode=original_store
    assert len(labels)==len(rows) and len(source)==len(h.episodes) and len(writes)==h.n_stored
    assert sha(shadow)==sha(h.w_ca3) and sha(shadow_seq)==sha(h.w_ca3_seq)
    assert float(h.w_ca3_assoc.norm())==0
    source_rows=torch.stack(source);all_rows=torch.tensor([v['cue'] for v in writes]).unsqueeze(1)
    bank=build(h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc,source_rows,all_rows,labels)
    metadata=dict(seed=seed,group=group,ticks=clock(c),capacity=h.capacity,base=base,weights=wt(h),records=records,writes=writes,admissions=admissions,
                  metrics=stats(bank,source_rows,all_rows),source_labels=labels,sll=int(c.spiking_language_loop.total_updates))
    return o,bank,metadata,unknown
def query(o,bank,txt,idx,seed,noise,arm):
    c=o.core_organism;h=c.life.hippo.episodic;original=h.ca3_retrieve;original_p=c._prepare_language_query
    rec=[];pre=[];phase={'name':'motor'}
    owner=bank.labels.index(txt) if txt in bank.labels else None
    def recall(x,cue_gain=.1):
        steps=max(2,int(h.cfg.ca3_steps*(1.5-.5*h._ach+.5*.5*(1.-h.theta_osc()))*(1.+.5*h.adenosine)))
        # Native stored weights are never modified. Perturb internal source cue only.
        raw=x.clone();z=noisy(x,noise if phase['name']=='source' else 0.,seed*100000+idx*100+len(rec))
        expected,met,history=retrieve(bank,z,steps,arm,cue_gain,True)
        if arm=='stock':
            actual=original(z,cue_gain=cue_gain)
            assert torch.equal(actual,expected) and h.last_ca3_metrics==met
        else:
            actual=expected;h.last_ca3_metrics=met
        rec.append(dict(phase=phase['name'],tick=h.tick_n,raw=vals(raw),raw_sha=sha(raw),cue=vals(z),cue_sha=sha(z),out=vals(actual),out_sha=sha(actual),
                        steps=steps,metric=met,history_active=[float((v>0).float().mean()) for v in history],
                        history_saturation=[float((v.abs()>.99).float().mean()) for v in history]))
        return actual
    def prepare(*args,**kwargs):
        phase['name']='source';before=clock(c);n=len(rec)
        out=original_p(*args,**kwargs);after=clock(c);p=c.life._last_hippo.hippo
        phase['name']='motor'
        assert len(rec)-n==after-before and rec[-1]['out_sha']==sha(p.ca3)
        pre.append(dict(before=before,after=after,record_index=len(rec)-1,raw_sha=sha(args[1]),resolved=sha(c._decoder_query(out[0],out[1])),
                        ec=sha(p.ec),dg=sha(p.dg),ca3=sha(p.ca3),context=sha(h._context_ema)))
        return out
    n0=h.n_stored;w=wt(h);tick0=clock(c);sll=int(c.spiking_language_loop.total_updates)
    with c.evaluation_context():
        h.ca3_retrieve=recall;c._prepare_language_query=prepare
        try:r=o.generate_response(txt,max_tokens=1,query_preparation_mode='consistent')
        finally:h.ca3_retrieve=original;c._prepare_language_query=original_p
        tick1=clock(c);assert len(pre)==1 and len(rec)==tick1-tick0 and h.n_stored==n0 and wt(h)==w
    assert clock(c)==tick0 and wt(h)==w and h.n_stored==n0 and int(c.spiking_language_loop.total_updates)==sll
    q=rec[pre[0]['record_index']];x=torch.tensor(q['cue']).unsqueeze(0)
    actual=torch.tensor(q['out']).unsqueeze(0)
    pscore=pre_score(x,bank.anchors,owner);outscore=score(actual,bank.anchors,owner)
    detached={}
    if arm=='stock':
        for name in ARMS:
            out,metric,hist=retrieve(bank,x,q['steps'],name,trace=True)
            out_s=score(out,bank.anchors,owner)
            detached[name]=dict(score=out_s,sha=sha(out),active=float(out.mean()),metric=metric,saturation=float((hist[-1].abs()>.99).float().mean()))
        assert detached['stock']['sha']==q['out_sha']
    return dict(seed=seed,index=idx,source=txt,owner=owner,noise=noise,arm=arm,before=tick0,after=tick1,ticks=tick1-tick0,
                pre=pre[0],records=rec,pre_score=pscore,out_score=outscore,detached=detached,
                result=r.get('pure_weight_generated_response',''),decoder=r.get('selected_decoder_decision_token_ids',[]))
def eval_owner(o,bank,meta,unknown,selected=None):
    c=o.core_organism;c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
    c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    seed=meta['seed'];rows=[]
    sources=bank.labels+[p for _,p in unknown]
    for i,txt in enumerate(sources):
        for noise in (0.,.20):
            for arm in (('stock',selected) if selected else ('stock',)):
                rows.append(query(o,bank,txt,i,seed,noise,arm))
        print('query',seed,i,len(rows),flush=True)
    return rows
def select(rows):
    # Only known calibration source cases, fixed lexical group; no unknown or heldout labels.
    scored={}
    for arm in ARMS:
        rr=[q for q in rows if q['owner'] is not None]
        exact=[q for q in rr if q['noise']==0];noise=[q for q in rr if q['noise']>0]
        def m(v):return sum(r['detached'][arm]['score']['unique'] for r in v)
        gain=sum(r['detached'][arm]['score']['target']-r['pre_score']['target'] for r in noise)/len(noise)
        margin=sum(r['detached'][arm]['score']['margin'] for r in noise)/len(noise)
        scored[arm]=dict(exact=m(exact),noise=m(noise),noise_gain=gain,noise_margin=margin)
    candidates=[a for a in ARMS if a!='stock']
    best=max(candidates,key=lambda a:(scored[a]['noise'],scored[a]['exact'],scored[a]['noise_gain'],scored[a]['noise_margin'],-ARMS.index(a)))
    return best,scored
def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--dir',type=Path,required=True)
    p.add_argument('--cal',nargs='+',type=int,default=[135,136]);p.add_argument('--held',nargs='+',type=int,default=[137,138]);p.add_argument('--selected')
    a=p.parse_args()
    assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert {n:hashlib.sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest() for n in ASSETS}==ASSETS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    calibration=[]
    for seed in a.cal:
        o,b,m,u=train(a,seed,'base');rows=eval_owner(o,b,m,u)
        data=dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,metadata=m,queries=rows,physical_ticks=m['ticks']+sum(q['ticks'] for q in rows))
        (a.dir/f'cal_{seed}.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n');calibration.extend(rows)
    selected,scored=select(calibration) if calibration else (a.selected,{})
    assert selected in ARMS and selected!='stock'
    (a.dir/'selection.json').write_text(json.dumps(dict(selected=selected,calibration=scored),indent=2)+'\n')
    print('SELECTED',selected,scored,flush=True)
    for seed in a.held:
        o,b,m,u=train(a,seed,'heldout');rows=eval_owner(o,b,m,u,selected)
        data=dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,metadata=m,queries=rows,physical_ticks=m['ticks']+sum(q['ticks'] for q in rows))
        (a.dir/f'held_{seed}.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
