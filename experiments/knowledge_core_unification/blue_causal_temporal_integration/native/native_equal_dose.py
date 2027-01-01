"""Actual full-vocab Coincidence role-addressed equal-dose localization.

Small typed-source teacher acquisition only, not qualified receiver. All
physical arms use a frozen same-owner checkpoint, one NKB Window / token, no
target in the schedule. Raw tissue states retained transiently; report hashes
and numeric contrasts, not weights, private upstream data or raw physiology.
"""
from __future__ import annotations
from pathlib import Path
import argparse,hashlib,json,random
import numpy as np
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from physical_window_extension import local_method,physical_frame,bits
from causal_schedule import causal_session,array,ARMS,OPTIONAL_ARMS

ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
SOURCES=(('Alice',' carries',' garden'),('Boris',' follows',' office'))
PROMPTS=('Alice carries a parcel in the garden.','Boris follows a visitor in the office.')
LABELS=('gold circle','silver square')


def audit_window(w,pred,inputs,record):
    frames=pred['frames'];tick_by={f.tick:f for f in frames}
    rows={(r['tick'],r['zone']):r for r in w['dendritic']}
    ii={(r.tick,r.zone):r for r in inputs if r.tick in tick_by}
    deliveries={(d['tick'],d['zone']):d for d in w['deliveries']}
    if len(rows)!=len(w['dendritic']) or set(rows)!=set(ii) or any(t not in tick_by or z not in tick_by[t].active for t,z in rows):
        raise RuntimeError('local native column rows/time/zone mismatch')
    direct=fallback=zero=basal=0;seen=set()
    allowed={(r['record'],r['role'],r['zone']):r['geometry'] for r in w['resonances']}
    for slot,d in deliveries.items():
        key=d['record'],d['kind'],d['zone']
        if key not in allowed or d['geometry']!=allowed[key]:raise RuntimeError('non-leased route delivered')
        if slot not in ii:raise RuntimeError('delivery missing actual column input')
        x=ii[slot].basal
        if hashlib.sha256(x.data).hexdigest()!=d['afferent']:raise RuntimeError('actual native basal hash differs from delivery')
        f=tick_by[d['tick']]
        ff=array(f.actual_afferents)
        if ff is None or ff[d['zone']].tobytes()!=x.data:raise RuntimeError('actual consumed basal frame mismatch')
        basal+=1
        if d['dose']>0:
            direct+=1;seen.add(key)
            if d['dose']>.101*d['base_norm']+1e-8:raise RuntimeError('dose cap')
        else:zero+=1
    if record is not None:
        if record.final.frames!=frames or len(record.final.deliveries)!=len(deliveries):raise RuntimeError('single window capture mismatch')
        for d in record.final.deliveries:
            if d.afferent!=ii[d.tick,d.zone].basal:raise RuntimeError('typed immutable delivery differs from actual column')
    return dict(rows=rows,inputs=ii,deliveries=deliveries,direct=direct,fallback=fallback,zero_dose=zero,
        basal_exact=basal,planner_deferred=len(w['deferred']),authorized_undelivered=len(set(allowed)-seen),
        active_roles=sorted(seen),ticks=w['ticks'])


def local_delta(a,b,from_tick):
    aa={k:v for k,v in a['rows'].items() if k[0]>from_tick};bb={k:v for k,v in b['rows'].items() if k[0]>from_tick}
    slots=sorted(set(aa)&set(bb));out=dict(common_local_slots=len(slots),unmatched_local_slots=len(set(aa)^set(bb)),
        compared_basal=0,changed_basal=0,basal_l2_sum=0.,changed_apical=0,apical_l2_sum=0.,
        branch_act_l2_sum=[0.]*7,branch_voltage_l2_sum=[0.]*7,changed_branch_act_slots=0,
        changed_branch_voltage_slots=0,vd_l2_sum=0.,vs_l2_sum=0.,changed_soma_slots=0,changed_spike_cells=0,timeline=[])
    for k in slots:
        da,db=a['deliveries'].get(k),b['deliveries'].get(k)
        row=dict(tick=k[0],zone=k[1],role_a=da['kind'] if da else None,role_b=db['kind'] if db else None,
                 record_a=da['record'] if da else None,record_b=db['record'] if db else None,
                 dose_a=da['dose'] if da else None,dose_b=db['dose'] if db else None)
        x,y=a['inputs'][k],b['inputs'][k]
        for name,xx,yy in [('basal',x.basal,y.basal),('apical',x.apical,y.apical)]:
            v,w=array(xx).astype(np.float64),array(yy).astype(np.float64)
            if v.shape!=w.shape:raise RuntimeError('paired column input shape drift')
            val=float(np.linalg.norm(v-w));out[name+'_l2_sum']+=val;out['changed_'+name]+=xx!=yy
            row[name+'_l2']=val;row[name+'_equal']=xx==yy
        out['compared_basal']+=1
        p,q=aa[k],bb[k]
        for field,key in [('branches','branch_act'),('branch_v','branch_voltage')]:
            v,w=np.asarray(p[field],dtype=np.float64),np.asarray(q[field],dtype=np.float64)
            if v.shape!=w.shape or v.shape[-1]!=7:raise RuntimeError('not 7 branch axes')
            z=v-w
            row[key+'_l2']=[float(np.linalg.norm(z[...,i])) for i in range(7)]
            for i in range(7):out[key+'_l2_sum'][i]+=row[key+'_l2'][i]
            out['changed_'+key+'_slots']+=not np.array_equal(v,w)
        for field in ('vd','vs'):
            v,w=np.asarray(p[field],dtype=np.float64),np.asarray(q[field],dtype=np.float64)
            if v.shape!=w.shape:raise RuntimeError('soma geometry drift')
            row[field+'_l2']=float(np.linalg.norm(v-w));out[field+'_l2_sum']+=row[field+'_l2']
            if field=='vs':out['changed_soma_slots']+=not np.array_equal(v,w)
        row['changed_spike_cells']=int(np.count_nonzero(np.asarray(p['spikes'])!=np.asarray(q['spikes'])))
        out['changed_spike_cells']+=row['changed_spike_cells'];out['timeline'].append(row)
    return out


def dose_match(a,b,from_tick):
    x={k:d for k,d in a['deliveries'].items() if k[0]>from_tick}
    y={k:d for k,d in b['deliveries'].items() if k[0]>from_tick}
    slots=sorted(set(x)&set(y));absmax=relmax=0.;abs_match=rel_match=0
    for k in slots:
        u,v=float(x[k]['dose']),float(y[k]['dose']);err=abs(u-v);rel=err/max(u,v,1e-12)
        absmax=max(absmax,err);relmax=max(relmax,rel);abs_match+=err<=1e-6;rel_match+=rel<=.05
    exact_slots=set(x)==set(y) and bool(slots)
    return dict(assigned_slots=len(set(x)|set(y)),matched_slot_identity=len(slots),slot_sets_equal=exact_slots,
                absolute_1e6_matched=abs_match,relative_5pct_matched=rel_match,
                pair_abs_1e6=exact_slots and abs_match==len(slots),pair_rel_5pct=exact_slots and rel_match==len(slots),
                max_abs_dose_error=absmax,max_rel_dose_error=relmax,
                dose_sum_a=sum(d['dose'] for d in x.values()),dose_sum_b=sum(d['dose'] for d in y.values()),
                order_changed_slots=sum((x[k]['record'],x[k]['kind'],x[k]['tile'])!=(y[k]['record'],y[k]['kind'],y[k]['tile']) for k in slots))


def mesh_delta(x,y,from_tick):
    aa={f.tick:f for f in x['frames'] if f.tick>from_tick};bb={f.tick:f for f in y['frames'] if f.tick>from_tick}
    out=dict(common_frames=len(set(aa)&set(bb)),unmatched_frames=len(set(aa)^set(bb)),mesh_l2_sum=0.,
        changed_mesh_frames=0,changed_final_source_cells=0,changed_spike_cells=0)
    for t in sorted(set(aa)&set(bb)):
        a,b=aa[t],bb[t]
        if a.mesh is not None and b.mesh is not None:
            v,w=array(a.mesh).astype(np.float64),array(b.mesh).astype(np.float64)
            out['mesh_l2_sum']+=float(np.linalg.norm(v-w));out['changed_mesh_frames']+=a.mesh!=b.mesh
        if a.final_source is not None and b.final_source is not None:
            out['changed_final_source_cells']+=int(np.count_nonzero(array(a.final_source)!=array(b.final_source)))
        out['changed_spike_cells']+=int(np.count_nonzero(array(a.spikes)!=array(b.spikes)))
    return out


def score_delta(a,b):
    v,w=a['score'].astype(np.float64),b['score'].astype(np.float64)
    x,y=a['features'].astype(np.float64),b['features'].astype(np.float64)
    return dict(vocabulary_count=v.size,score_l2=float(np.linalg.norm(v-w)),score_max_abs=float(np.abs(v-w).max()),
        feature_l2=float(np.linalg.norm(x-y)),same_argmax=int(np.argmax(v))==int(np.argmax(w)),
        score_equal=np.array_equal(v,w),feature_equal=np.array_equal(x,y))


def public_arm(a):
    rows=[dict(direct=x['direct'],fallback=x['fallback'],zero_dose=x['zero_dose'],basal_exact=x['basal_exact'],
               planner_deferred=x['planner_deferred'],authorized_undelivered=x['authorized_undelivered'],
               active_roles=x['active_roles'],ticks=x['ticks']) for x in a['audits']]
    return dict(physical_ticks=a['result']['physical_ticks'],output_metrics={k:a['result'][k] for k in ('empty','immediate_eos','learned_eos','content_exact','completed_correct')},
        decoder_windows=len(rows),windows=rows,decisions=a['data']['decisions'],
        score_hashes=[hashlib.sha256(p['score'].tobytes()).hexdigest() for p in a['predictions']],
        mesh_events=[p['event'] for p in a['predictions']],rollback=True)


def run(root,seed,canonical=False):
    for n,h in ASSETS.items():
        if hashlib.sha256((root/'data/gpt2'/n).read_bytes()).hexdigest()!=h:raise RuntimeError('tokenizer pin')
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    q=Flat(root,workers=1,cpu_threads=1,seed=seed,
           integration_config=IntegrationConfig(language_full_window=True,ticks_per_token=4),
           cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=True)
    try:
        loop=q.spiking_language_loop
        loop.ensure_tokens(list(range(50257)))
        if loop.token_ids!=list(range(50257)):raise RuntimeError('full vocabulary missing')
        q.configure_online_learning(enabled=False)
        bank=NativeKnowledgeCore(2,Layout(width=512),seed=seed)
        hs=[]
        for parts in SOURCES:
            off=0;fields=[]
            for literal,n in zip(parts,bank.layout.roles,strict=True):
                v=torch.stack([q.get_vec64(t) for t in q.encode_text(literal)]).mean(0).detach().cpu().numpy()
                fields.append(v[off:off+n]);off+=n
            hs.append(HarmonicCode.from_fields(bank.layout,fields))
        for prompt,label in zip(PROMPTS,LABELS,strict=True):
            if set(q.encode_text(prompt))&set(q.encode_text(label)):raise RuntimeError('teacher token leak')
            for tok in q.encode_text(prompt)+q.encode_text(label):q.get_vec64(tok)
        train_start=int(q.chemistry.tick);acq=[]
        for i,(prompt,label,h) in enumerate(zip(PROMPTS,LABELS,hs,strict=True)):
            pair=TokenizedDialogPair('blue-role-equal-dose',q.encode_text(prompt),q.encode_text(label))
            with q.native_knowledge_session(bank,h,mode='observe',budget=2) as s:
                stats=q.train_wave_with_neuromodulator_reward([pair],wave_idx=i+1,
                        training_modules=('spiking','hippocampus','dendritic','onset'))
            acq.append(s.learn_observed(f'page-{i}') if stats.get('spiking_token_updates',0)>0 else 'native_no_update')
        training=int(q.chemistry.tick)-train_start
        q.life.cfg.ticks_per_token=8
        q.moe_cortex.capture_zone_afferents=True
        bank_sha=bank.fingerprint();cases=[]
        if len(bank.pages)<2:
            return dict(seed=seed,physical_ticks=training,train_ticks=training,acquisition=acq,page_count=len(bank.pages),
                cases=[],qualification='two pages not acquired; no paired continuation')
        view=CoordinateView(q,bank);p,j=bank.pages
        same=view.compose(*(view.address(p.key,r) for r in ROLES))
        mixed=view.compose(view.address(p.key,'object'),view.address(j.key,'relation'),view.address(p.key,'context'))
        for i,(name,lease) in enumerate((('same',same),('mixed',mixed))):
            pair=GenerationCase(f'role-causal-{i}','source_transport',PROMPTS[0],(LABELS[0],))
            pre=capture_native_checkpoint(q);arms={}
            for arm in (*ARMS,*OPTIONAL_ARMS) if canonical else ARMS:
                predictions=[];orig=loop.predict
                def predict(out,token_ids,*a,**kw):
                    frames=tuple(map(physical_frame,out.zone_event_frames))
                    logits=orig(out,token_ids,*a,**kw)
                    if list(token_ids)!=list(range(50257)) or logits.numel()!=50257:raise RuntimeError('vocab truncated')
                    predictions.append(dict(frames=frames,score=logits.detach().cpu().numpy().copy(),
                        features=loop.last_features.detach().cpu().numpy().copy(),event=bool(loop.last_spike_nonzero)))
                    return logits
                from role_prefix_bridge import observe as observer
                with causal_session(q,bank,view,lease,lease.h,arm=arm,prefix_observer=observer if arm not in ('stock','clock') else None) as data:
                    with local_method(loop,'predict',predict):
                        result=run_native_generation_probe(q,[pair],max_tokens=2,max_physical_ticks=1000,max_seconds=180.,
                                                            mesh_recovery_extra_windows=0,release_adaptation=False)
                if capture_native_checkpoint(q)!=pre or bank.fingerprint()!=bank_sha:raise RuntimeError('rollback leak')
                if len(data['windows'])!=len(predictions):raise RuntimeError('multiple finish/decode')
                audits=[]
                for k,(w,pred) in enumerate(zip(data['windows'],predictions,strict=True)):
                    rec=data['records'][k] if data['records'] else None
                    audits.append(audit_window(w,pred,data['inputs'],rec))
                arms[arm]=dict(data=data,result=result,predictions=predictions,audits=audits)
            a,b=arms['clock'],arms['observe']
            if a['data']['windows']!=b['data']['windows'] or a['data']['inputs']!=b['data']['inputs']:
                raise RuntimeError('no-op changed actual tissue states')
            for x,y in zip(a['predictions'],b['predictions'],strict=True):
                if x['frames']!=y['frames'] or not np.array_equal(x['score'],y['score']) or not np.array_equal(x['features'],y['features']):
                    raise RuntimeError('no-op changed exact MESH/score')
            prefix=b['data']['records'][0].prefix
            for arm in (('structured','order_sham',*OPTIONAL_ARMS) if canonical else ('structured','order_sham')):
                if arms[arm]['data']['records'][0].prefix!=prefix:raise RuntimeError('pre-action wave differs')
            comparisons={}
            for x,y in [('structured','order_sham'),('structured','observe'),('observe','stock')]+([('canonical','canonical_sham'),('canonical','observe')] if canonical else []):
                u,v=arms[x],arms[y]
                ii,jj=u['audits'][0],v['audits'][0]
                du=dose_match(ii,jj,prefix.boundary)
                comparisons[x+' vs '+y]=dict(dose=du,local=local_delta(ii,jj,prefix.boundary),
                    mesh=mesh_delta(u['predictions'][0],v['predictions'][0],prefix.boundary),
                    decoder=score_delta(u['predictions'][0],v['predictions'][0]))
            cases.append(dict(lease=name,exact_noop=True,exact_first_prefix=True,comparisons=comparisons,
                              arms={k:public_arm(v) for k,v in arms.items()}))
        return dict(seed=seed,train_ticks=training,acquisition=acq,page_count=len(bank.pages),
            physical_ticks=training+sum(a['physical_ticks'] for c in cases for a in c['arms'].values()),cases=cases,
            registered_vocab=50257,architecture=loop.architecture_id,torch=torch.__version__,cuda=torch.cuda.is_available(),
            baseline='aa05ed1a466d3bafdaa805b7366ef921a59d864a',qualification='actual full-vocab local physical contrast, not trained-receiver native semantic qualification')
    finally:q.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--canonical',action='store_true');a=p.parse_args()
    a.output.write_text(json.dumps(run(a.root,a.seed,a.canonical),indent=2,allow_nan=False))
