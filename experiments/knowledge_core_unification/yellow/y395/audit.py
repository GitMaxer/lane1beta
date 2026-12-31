"""Y395 disjoint calibrated event budget audit."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y295.native import unpack
from ..y350.relation import world,key,centered,fit,transform,compose,CONTEXT,drive
from ..y379.route import StrictRoute
from ..y250.readout import metrics,target
from ..y332.geometry import old_span
from ..y334.secant import step
from ..y360.monotone import update
from ..y343.normalize import normalize
from ..y344.project import project
from ..y313.native import address
from experiments.knowledge_core_unification.global_merge.native_memory_response import interact

from ..y391.guard import GUARD
from .profile import conservative
MODES=('stock','keyed','shuffled','zero','cal_keyed','cal_sham','cal_wrong','cal_zero')
STATES=('trained_calibrated',)
def unit(x):
    x=np.asarray(x,dtype=float).reshape(-1);n=np.linalg.norm(x)
    return x/n if n>1e-12 else None

def features(z,seed,ctx):
    raw=unpack(z['raw']);src=unpack(z['sources'])
    return {'basal':centered(unpack(z['lanes']['basal']),seed,'factor',ctx),
            'mesh':unit(raw*(src>=0)),'spikes':unit(unpack(z['lanes']['spikes']))}

def validate_rows(r):
    rows=r['rows'];assert len(rows)==8
    for i,z in enumerate(rows):
        if i:assert z['tick']==rows[i-1]['tick']+1
        raw=unpack(z['raw']);src=unpack(z['sources'])
        assert raw.shape==src.shape==(128,) and np.isfinite(raw).all() and np.isin(src,(-2,-1,0,1)).all()
        np.testing.assert_array_equal(raw==0,src==-1)
        assert np.count_nonzero(src>=0)==z['current_events']
    first=next((i for i,z in enumerate(rows) if z['current_events']>0),None)
    assert r['first']==first
    return None if first is None else rows[first]

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];body,_,anchors,subjects,_,_=world(seed);mem=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert mem.generation==m['memory256'] and large.generation==m['memory512'] and c['physical_ticks']==1296 and c['rollback_exact'] and c['no_native_training']
    ac=c['arms']['factor'];G=m['groups'];assert ac['probe_subjects']==G['held'][:4]
    xs=[];ys=[];M=np.zeros((256,32));N=M.copy();A={};pairs={k:{} for k in ('B','C')};geo={k:{} for k in CONTEXT};protos={s:{k:[] for k in ('basal','mesh','spikes','voltage','margin','v_d','temporal_mesh','temporal_spikes','temporal_margin')} for s in subjects};source={s:[] for s in subjects};context={k:[] for k in CONTEXT}
    def observed(r):
        s,ctx=r['source'],r['context'];k=key(s,ctx);p,ps=qualified(mem,k)
        assert (p,ps)==qualified(large,k) and p==r['proof'] and canonical(ps)==canonical(r['pins'])
        z=validate_rows(r);assert z is not None
        f=features(z,seed,ctx);assert f['basal'] is not None
        return s,ctx,f,target(factual(body,_probe(k)).paired)
    assert len(ac['trainA'])==32
    for r in ac['trainA']:
        s,ctx,f,y=observed(r);assert ctx=='A';x=f['basal'];np.testing.assert_array_equal(y,r['write']['teacher'])
        M,_=step(M,x,y,old_span(xs,256),2);N,_=update(N,x,y,xs,ys);xs.append(x);ys.append(y);A[s]=y
        geo[ctx].setdefault(s,[]).append(x)
        for k,v in f.items():
            if v is not None:protos[s][k].append(v)
        source[s].append(r['ids']);context[ctx].append(r['ids'])
    np.testing.assert_array_equal(M,unpack(ac['operator']));np.testing.assert_array_equal(N,unpack(ac['monotone_operator']));Q=old_span(xs,256)
    for ctx,rr in ac['other'].items():
        assert len(rr)==16
        for r in rr:
            s,k,f,y=observed(r);assert k==ctx and s in G['paired']
            geo[ctx].setdefault(s,[]).append(f['basal']);context[ctx].append(r['ids'])
            if ctx in pairs:np.testing.assert_array_equal(y,r['pair']);pairs[ctx][s]=(A[s],y)
            else:assert r['pair'] is None
    T={ctx:fit([pairs[ctx][s][0] for s in G['paired']],[pairs[ctx][s][1] for s in G['paired']]) for ctx in pairs}
    T['D']=compose(T['B'],T['C']);T['E']=compose(T['C'],T['B']);assert T==ac['transforms']
    D={ctx:np.stack([np.mean(geo['A'][s],axis=0) for s in G['paired']]).mean(0)-np.stack([np.mean(geo[ctx][s],axis=0) for s in G['paired']]).mean(0) for ctx in ('B','C','D','E')}
    for k,v in D.items():np.testing.assert_array_equal(v,unpack(ac['charts'][k]))
    for s,fs in protos.items():
        for k,v in fs.items():fs[k]=unit(np.mean(v,axis=0)) if v else None
    route=StrictRoute(mem,source,context);assert ac['route_controls_state_neutral']
    for r in ac['route_controls']:assert route.route(r['ids']) is None
    def feat(r,z):
        f={k:None for k in ('basal','mesh','spikes','voltage','margin','v_d','temporal_mesh','temporal_spikes','temporal_margin')}
        if z is None:return f
        f.update(features(z,seed,r['context']))
        for k in ('voltage','v_d'):
            v=unpack(z['lanes'][k]).astype(float);f[k]=unit(v-v.mean(axis=1,keepdims=True))
        v=unpack(z['lanes']['voltage']).astype(float)-unpack(z['lanes']['threshold']).astype(float);f['margin']=unit(v-v.mean(axis=1,keepdims=True))
        ms=[];sp=[];mg=[]
        for zz in r['rows']:
            ms.append(unpack(zz['raw'])*(unpack(zz['sources'])>=0));sp.append(unpack(zz['lanes']['spikes']))
            gap=unpack(zz['lanes']['voltage']).astype(float)-unpack(zz['lanes']['threshold']).astype(float);mg.append(gap-gap.mean(axis=1,keepdims=True))
        f['temporal_mesh']=unit(np.stack(ms));f['temporal_spikes']=unit(np.stack(sp));f['temporal_margin']=unit(np.stack(mg))
        return f
    out={};all_rows={};candidate_prototypes={'keyed':{},'cal_keyed':{}}
    assert len(ac['read'])==32 and len(ac['prototypes'])==32
    references={(r['kind'],r['source']):r for r in ac['prototypes']+ac['read'] if r['mode']=='keyed'};assert len(references)==8
    fit_schedules={s:np.array([[int(unpack(z['lanes']['spikes'])[i].sum()) for i in range(2)] for z in references['prototype',s]['rows']],dtype=int) for s in ac['probe_subjects']}
    budgets={s:conservative(np.stack([v for k,v in fit_schedules.items() if k!=s])).tolist() for s in ac['probe_subjects']};assert budgets==ac['budgets']
    for r in ac['prototypes']+ac['read']:
        s,ctx,mode,ss,kind=(r[k] for k in ('source','context','mode','snapshot','kind'))
        assert s in ac['probe_subjects'] and ctx=='A' and mode in MODES and ss in STATES and kind in ('prototype','held')
        idx=(ss,s,ctx,mode);assert kind=='prototype' or idx not in all_rows
        actual=route.route(r['ids']);assert actual is not None and actual[0]==key(s,ctx) and tuple(r['resolved']['key'])==actual[0] and r['resolved']['proof']==actual[1] and canonical(r['resolved']['pins'])==canonical(actual[2])
        cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float)
        if mode in ('stock','zero','cal_zero'):
            np.testing.assert_array_equal(x,cue if mode=='stock' else np.zeros_like(cue));assert r['drive'] is None and r['drive_source'] is None
        else:
            chosen=ac['probe_subjects'][(ac['probe_subjects'].index(s)+1)%4] if mode in ('shuffled','cal_wrong') else s
            assert r['drive_source']==chosen and r['drive']==[drive(seed,'factor',chosen,ctx,i) for i in range(2)]
            np.testing.assert_allclose(x,interact(cue,address(key(chosen,ctx)),.75),atol=2e-6,rtol=0.)
        amps=m['amplitudes'];mass=0. if r['drive'] is None else sum(len(v)*amps[i] for i,v in enumerate(r['drive']))
        assert abs(mass-r['configured_mass'])<1e-8
        delivered=0. if r['drive'] is None else sum(sum(len(r['drive'][i])*amps[i] for i in z['active']) for z in r['rows'])
        assert abs(delivered-r['delivered_mass'])<1e-8
        for ti,z in enumerate(r['rows']):
            tonic=unpack(z['lanes']['tonic']);basal=unpack(z['lanes']['basal'])
            for i in range(2):
                if i not in z['active']:np.testing.assert_array_equal(tonic[i],np.zeros(128));continue
                expected=np.full(128,1.5,dtype='f4')
                if mode.startswith('cal_'):
                    rec=z['local_receipts'][str(i)];target_count=int(budgets[s][ti][i]);assert rec['target']==target_count
                    if rec['admitted']:
                        gap=unpack(rec['gap']).astype(float);slope=unpack(rec['slope']).astype(float);el=unpack(rec['eligible']).astype(bool);sp=unpack(rec['baseline_spikes']).astype(bool)
                        assert np.array_equal(sp,el&(gap>0));assert int(sp.sum())==rec['base_count']
                        expected=tonic[i]
                        assert np.isfinite(expected).all() and np.all(expected>=0) and np.all(expected<=6) and np.array_equal(expected*256,np.rint(expected*256))
                        actual=unpack(z['lanes']['voltage'])[i].astype(float)-unpack(z['lanes']['threshold'])[i].astype(float)
                        pred=gap+slope*(expected.astype(float)-1.5);err=float(np.max(abs(actual-pred)))
                        assert abs(err-rec['max_margin_error'])<=2e-5 and int(unpack(z['lanes']['spikes'])[i].sum())==rec['actual_count']
                        mask=el&(pred>0)
                        if rec['admitted_mask']:assert int(mask.sum())==target_count and np.all(abs(pred[el])>GUARD-1e-8)
                        else:np.testing.assert_array_equal(expected,np.full(128,1.5,dtype='f4'))
                else:assert not z['local_receipts']
                np.testing.assert_array_equal(tonic[i],expected);assert float(tonic[i].astype(float).sum())==192.
        z=validate_rows(r);f=feat(r,z)
        if kind=='prototype':
            assert ctx=='A'
            if mode in candidate_prototypes:candidate_prototypes[mode][s]=f
            continue
        y=target(factual(body,_probe(key(s,ctx))).paired);pred=None
        if f['basal'] is not None:
            if ctx=='A':pred=f['basal']@N
            else:
                x=unit(f['basal']+D[ctx]);v,_=normalize(x,N,Q) if x is not None else (None,None)
                if v is not None:pred=project(transform(v,T[ctx]))
        all_rows[idx]=(r,f,y,pred)
    assert all(len(v)==4 for v in candidate_prototypes.values())
    def classify(f,kind,mode):
        if f is None:return None
        fam='cal_keyed' if mode.startswith('cal_') else 'keyed'
        cand=sorted(((float(f@fs[kind]),s) for s,fs in candidate_prototypes[fam].items() if fs[kind] is not None),reverse=True)
        return cand[0][1] if len(cand)>1 and cand[0][0]-cand[1][0]>1e-12 else None
    for ss in STATES:
        out[ss]={}
        for mode in MODES:
            rr=[v for idx,v in all_rows.items() if idx[0]==ss and idx[3]==mode];assert len(rr)==4
            hits=[v for v in rr if v[0]['first'] is not None];valid=[v for v in rr if v[3] is not None];present=absent=tp=tn=complete=0;ys0=[];ps0=[]
            for r,f,y,p in rr:
                truth=y.reshape(-1,4)[:,0]>0;present+=int(truth.sum());absent+=int((~truth).sum())
                if p is not None:
                    mask=p.reshape(-1,4)[:,0]>=.5;tp+=int(np.sum(mask&truth));tn+=int(np.sum(~mask&~truth));complete+=int(np.array_equal(mask,truth));ys0.append(y);ps0.append(p)
            a=[v for v in rr if v[0]['context']=='A'];identity={k:sum(classify(f[k],k,mode)==r['source'] for r,f,y,p in a) for k in ('basal','mesh','spikes','voltage','margin','v_d','temporal_mesh','temporal_spikes','temporal_margin')}
            out[ss][mode]=dict(attempts=4,events_present=len(hits),event_ticks=sum(int(z['current_events']>0) for v in rr for z in v[0]['rows']),current_events=sum(z['current_events'] for v in rr for z in v[0]['rows']),valid_m=len(valid),
                mse=None if not valid else float(np.mean((np.stack(ys0)-np.stack(ps0))**2)),all_attempt_mask_balanced_accuracy=(tp/present+tn/absent)/2,complete_mask=complete,A_identity=identity,A_attempts=4,configured_mass=sum(v[0]['configured_mass'] for v in rr),delivered_mass=sum(v[0]['delivered_mass'] for v in rr),tonic_mass=sum(float(unpack(z['lanes']['tonic']).astype(float).sum()) for v in rr for z in v[0]['rows']),spikes=sum(int(unpack(z['lanes']['spikes']).sum()) for v in rr for z in v[0]['rows']))
        for s in ac['probe_subjects']:
            for ctx in ('A',):
                for modes in (('keyed','shuffled'),('cal_keyed','cal_wrong'),('cal_keyed','cal_sham')):
                    a=all_rows[ss,s,ctx,modes[0]][0];b=all_rows[ss,s,ctx,modes[1]][0];assert a['configured_mass']==b['configured_mass'];np.testing.assert_allclose(np.linalg.norm(unpack(a['input'])),np.linalg.norm(unpack(b['input'])),atol=2e-6,rtol=0.)
    local={}
    for mode in MODES:
        rows=[r for r in ac['read']+ac['prototypes'] if r['mode']==mode]
        receipts=[v for r in rows for z in r['rows'] for v in z['local_receipts'].values()]
        got=[v for v in receipts if v['admitted']];matched=0;zones=0;reference_spikes=0;actual_spikes=0
        if mode.startswith('cal_'):
            for r in rows:
                baseline=references[r['kind'],r['source']]
                for ti,(z,bz) in enumerate(zip(r['rows'],baseline['rows'],strict=True)):
                    for i in range(2):
                        aa=int(unpack(z['lanes']['spikes'])[i].sum());bb=int(budgets[r['source']][ti][i]);zones+=1;matched+=int(aa==bb);reference_spikes+=bb;actual_spikes+=aa
        local[mode]=dict(disposable_clones_admitted=len(got),refused=len(receipts)-len(got),solutions=sum(v['admitted_mask'] for v in got),optimal=sum(v['solution_status']=='optimal' for v in got),count_mismatch=sum(v['actual_count']!=v['target'] for v in got),margin_mismatch=sum(v['max_margin_error']>2e-5 for v in got),max_margin_error=max((v['max_margin_error'] for v in got),default=0.),l1_total=sum(v['l1'] for v in got),reference_zones=zones,matched_reference_zones=matched,total_actual_spikes=actual_spikes,total_reference_spikes=reference_spikes)
    d=out['trained_calibrated'];primary={k:d['cal_keyed']['A_identity'][k]>max(d['keyed']['A_identity'][k],d['cal_sham']['A_identity'][k],d['cal_wrong']['A_identity'][k],d['cal_zero']['A_identity'][k]) for k in ('temporal_mesh','temporal_spikes')}
    primary['same_reference']=all(v['matched_reference_zones']==v['reference_zones'] and v['margin_mismatch']==0 for v in local.values())
    primary['held_total_budget']=all(sum(budgets[r['source']][i][j] for i in range(8) for j in range(2))<=sum(int(unpack(z['lanes']['spikes']).sum()) for z in r['rows']) for r in ac['read'] if r['mode']=='keyed')
    return dict(seed=seed,physical_ticks=1296,matched_attempts=32,prototype_attempts=32,route_controls=len(ac['route_controls']),source_updates=len(xs),exact_operator_coordinates=M.size+N.size,all_attempts=out,downstream_primary=primary,local_receipts=local,qualified_diagnostic=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(x.read_text())) for x in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(res,indent=2))
if __name__=='__main__':main()
