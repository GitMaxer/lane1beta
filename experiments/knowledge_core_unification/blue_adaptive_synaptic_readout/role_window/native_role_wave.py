"""Small actual native acquired-page transport only; no receiver qualification."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
from collections import Counter
import numpy as np
import torch

from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from experiments.knowledge_core_unification.decoupled_hdc_zap import native_audit as baseline
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from role_window import role_wave_session
from physical_window_extension import local_method,physical_frame,bits

def address(x):
    return dict(role=x.role,record=x.record,page_revision=x.page_revision,page_sha=x.page_sha,event=x.event,field_sha=x.field_sha)

def row(r):
    a=r.admission
    return dict(source=a.input_source,lease=a.lineage,revision=a.revision,epoch=a.context_epoch,ca3=a.ca3,budget=a.budget,
        routes=[dict(address=address(p.address),zone=p.zone,tile=p.tile,geometry=p.geometry.sha,weight=p.original_weight) for p in a.routes],
        first_frames=[dict(tick=f.tick,spikes=f.spikes.sha,mesh=f.mesh.sha if f.mesh else None,final=f.final_source.sha if f.final_source else None) for f in r.prefix.frames],
        first_deliveries=[dict(tick=d.tick,zone=d.zone,record=d.record,role=d.kind,tile=d.tile,geometry=d.geometry.sha,
                               weight=d.original_weight,dose=d.requested_dose,afferent=d.afferent.sha) for d in r.prefix.deliveries],
        second_deliveries=[dict(tick=d.tick,zone=d.zone,record=d.record,role=d.kind,tile=d.tile,geometry=d.geometry.sha,
                                weight=d.original_weight,dose=d.requested_dose,afferent=d.afferent.sha) for d in r.final.deliveries[len(r.prefix.deliveries):]],
        direct_first=r.direct_first,direct_second=r.direct_second,fallback=r.fallback_deliveries,zero_dose=r.zero_dose,
        planner_deferred=[address(x) for x in r.planner_deferred],authorized_undelivered=[address(x) for x in r.authorized_undelivered],
        delivered_roles=[address(x) for x in r.delivered_roles],second_new_roles=[address(x) for x in r.second_new_roles],
        second_dose=r.second_dose,token_events=r.token_events,ticks=len(r.final.frames),
        prefix_diagnostic=json.loads(r.prefix_diagnostic) if r.prefix_diagnostic is not None else None)

def counted(windows):
    direct=zero=fallback=0;pending=[]
    for w in windows:
        planned={(r['record'],r['role'],r['zone']):r['geometry'] for r in w['resonances']}
        actual=set()
        for d in w['deliveries']:
            if d['dose']<=0:zero+=1;continue
            k=d['record'],d['kind'],d['zone']
            if k in planned and d['geometry']==planned[k]:direct+=1;actual.add(k)
            elif d['record'] in ('source','source_only'):fallback+=1
            else:raise RuntimeError('unqualified positive native delivery')
        pending.append(dict(planner=len(w['deferred']),undelivered=len(set(planned)-actual)))
    return dict(direct=direct,fallback=fallback,zero_dose=zero,pending=pending)

def run(root,seed,bridge=False):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    (root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in baseline.VOCAB}))
    (root/'merges.txt').write_text('#version: 0.2\n')
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    q=fixture.owner(seed,root)
    q.ba44_syntax_enabled=True;q.ba44_syntax_gain=float(q.ba44_syntax_bridge.SNN_SYNTAX_GAIN)
    q.life.cfg.ticks_per_token=4;q.life.cfg.language_full_window=True
    bank=NativeKnowledgeCore(2,Layout(width=512),seed=seed)
    rng=np.random.default_rng(seed+42)
    sources={k:HarmonicCode.from_fields(bank.layout,[rng.normal(size=n) for n in bank.layout.roles]) for k in baseline.A_TRAIN}
    mapping=(6,7);training=[];acquired=[]
    # Two explicitly typed source observations (not a trained language owner).
    for i,k in enumerate(baseline.A_TRAIN*(3 if bridge else 1)):
        h=sources[k]
        with q.native_knowledge_session(bank,h,mode='observe',budget=2) as s:
            lesson=baseline._train_lesson(q,None,'stock',k,mapping,i+1,'A')
        acquired.append(s.learn_observed(f'page-{i%2}') if lesson['updates'] else 'native_no_update')
        training.append(lesson['ticks'])
    if bridge:q.moe_cortex.capture_zone_afferents=True
    q.life.cfg.ticks_per_token=8;before=bank.fingerprint();v=CoordinateView(q,bank)
    pages=bank.pages
    if len(pages)<2:
        return dict(seed=seed,qualification='two page acquisition failed, no continuation claims',acquisition=acquired,
                    train_ticks=sum(training),physical_ticks=sum(training),page_count=len(pages),cases=[])
    page,other=pages
    leases={'same':v.compose(*(v.address(page.key,r) for r in ROLES)),
            'mixed':v.compose(v.address(page.key,'object'),v.address(other.key,'relation'),v.address(page.key,'context'))}
    key=baseline.A_TRAIN[0];cases=[]
    for name,l in leases.items():
        pre=capture_native_checkpoint(q);arms={}
        for arm in (('clock','observe','bridge_observe') if bridge else ('clock','observe','unread_first','repeat_prefix','reverse_order')):
            predictions=[];loop=q.spiking_language_loop;orig=loop.predict
            def predict(out,token_ids,*a,**kw):
                frames=tuple(map(physical_frame,out.zone_event_frames))
                scores=orig(out,token_ids,*a,**kw)
                predictions.append(dict(frames=frames,score=bits(scores).sha,features=bits(loop.last_features).sha,
                                        vocab=tuple(map(int,token_ids)),event=bool(loop.last_spike_nonzero)))
                return scores
            observer=None
            if arm=='bridge_observe':
                from role_prefix_bridge import observe as observer
            with role_wave_session(q,bank,v,l,l.h,mode='observe' if arm=='bridge_observe' else arm,budget=2,prefix_observer=observer) as report:
                with local_method(loop,'predict',predict):
                    output=baseline._run_free(q,None,'stock',key,mapping)
            if capture_native_checkpoint(q)!=pre or bank.fingerprint()!=before:raise RuntimeError('state rollback leak')
            windows=report['windows'];records=report['records']
            if len(windows)!=len(predictions):raise RuntimeError('one decode/finish per token violated')
            if arm!='clock':
                if len(records)!=len(predictions):raise RuntimeError('missing physical prefix')
                for r,p in zip(records,predictions,strict=True):
                    if r.final.frames!=p['frames']:raise RuntimeError('ordered frame payload lost before MESH/SLL')
                    if bridge:
                        for d in r.final.deliveries:
                            f=r.final.frames[d.tick-r.final.start-1]
                            if f.actual_afferents is None:raise RuntimeError('actual native afferent missing')
                            ff=np.frombuffer(f.actual_afferents.data,dtype=np.float32).reshape(f.actual_afferents.shape)
                            if ff[d.zone].tobytes()!=d.afferent.data:raise RuntimeError('actual basal afferent mismatch')
                        if arm=='bridge_observe':
                            data=json.loads(r.prefix_diagnostic)
                            if not data['compact_temporal_diagnostics']['available'] or data['native_utility_qualified'] or data['action'] is not None:
                                raise RuntimeError('bridge diagnostic did not qualify capture-only contract')
            arms[arm]=dict(ticks=output['ticks'],tokens=output['tokens'],eos=output['natural_eos'],exact=output['exact'],
                ca3=output['ca3_query'],windows=windows,records=records,predictions=predictions)
        a,b=arms['clock'],arms['observe']
        if any(a[k]!=b[k] for k in ('ticks','tokens','eos','exact','ca3','windows','predictions')):
            raise RuntimeError('RACR no-op observer changed physical behavior')
        if bridge:
            z=arms['bridge_observe']
            if any(a[k]!=z[k] for k in ('ticks','tokens','eos','exact','ca3','windows','predictions')):
                raise RuntimeError('prefix diagnostic changed native physics or score')
        prefix=b['records'][0].prefix
        for arm in set(arms)-{'clock','observe'}:
            if arms[arm]['records'][0].prefix!=prefix:raise RuntimeError('first actual wave not identical')
        public={}
        for arm,a in arms.items():
            public[arm]={k:a[k] for k in ('ticks','tokens','eos','exact','ca3')}
            public[arm].update(counts=counted(a['windows']),windows=len(a['windows']),
                scores=[p['score'] for p in a['predictions']],features=[p['features'] for p in a['predictions']],
                mesh=[[(f.tick,f.mesh.sha if f.mesh else None) for f in p['frames']] for p in a['predictions']],
                events=[p['event'] for p in a['predictions']],records=[row(r) for r in a['records']],
                basal_exact_deliveries=sum(len(r.final.deliveries) for r in a['records']) if bridge else None)
        cases.append(dict(lease=name,exact_noop=True,exact_first_prefix=True,arms=public))
    return dict(seed=seed,width=512,registered_vocab=9,acquisition=acquired,page_count=len(bank.pages),
                train_ticks=sum(training),physical_ticks=sum(training)+sum(a['ticks'] for c in cases for a in c['arms'].values()),cases=cases,
                qualification='actual role lease transport + 8-tick single physical Window, not autonomous language',bridge_capture=bridge)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--bridge',action='store_true');a=p.parse_args()
    a.output.write_text(json.dumps(run(a.root,a.seed,a.bridge),indent=2,allow_nan=False))
