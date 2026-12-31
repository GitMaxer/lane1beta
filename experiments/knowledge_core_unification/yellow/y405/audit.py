"""Y405 independent expanded source-disjoint calibration audit."""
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
from ..y395.profile import conservative
from ..y397.verify import strict_local,full_row,typed,frame,validate_rows as sealed_rows
CONTEXTS=('A',)
MODES=('stock','keyed','shuffled','zero','cal_keyed','cal_sham','cal_wrong','cal_zero','broad_keyed','broad_sham','broad_wrong','broad_zero')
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

def structural(c):
    m=c['manifest'];ar=c['arms']['factor'];G=m['groups'];subjects=m['subjects'];anchors=m['anchors'];clock=m['clock']
    assert m['seed'] in (25501,25503,25507) and len(clock)==2 and len(set(subjects))==16 and len(set(anchors))==4 and not(set(subjects)&set(anchors))
    start=clock[1];assert G['paired']==subjects[:8] and G['held']==subjects[8:] and ar['probe_subjects']==G['held'][:4]
    assert [r['source'] for r in m['cal']]==anchors
    for r in m['cal']:
        assert len(r['rows'])==4
        for i,z in enumerate(r['rows']):
            assert z['tick']==start+i+1
            frame(dict(z,lanes={k:z['lanes'][k] for k in ('voltage','threshold','refractory','spikes','basal')}),full=True)
    t=start
    for ctx,rr,wanted in [('A',ar['trainA'],subjects)]+[(k,ar['other'][k],G['paired']) for k in ('B','C','D','E')]:
        assert [r['source'] for r in rr]==[s for s in wanted for _ in range(2)] and all(r['context']==ctx for r in rr)
        for r in rr:sealed_rows(r,start=t,full=False);t+=8
    assert t==start+768 and len(ar['route_controls'])==48
    mass=local=0;attempts=0
    assert len(ar['fit_rows'])==32
    for r,train in zip(ar['fit_rows'],ar['trainA'],strict=True):
        assert r['kind']=='fit' and r['mode']=='keyed' and r['source']==train['source'] and r['context']=='A' and r['ids']==train['ids'] and r['cue']==train['cue']
        assert r['snapshot']=='trained_calibrated' and r['drive_source']==r['source']
        v,num=full_row(r,t,False);mass+=v;local+=num;attempts+=1
    for kind,rr in [('prototype',ar['prototypes']),('held',ar['read'])]:
        table={};expected={(s,ctx,mode) for s in ar['probe_subjects'] for ctx in CONTEXTS for mode in MODES}
        for r in rr:
            k=(r['source'],r['context'],r['mode']);assert k in expected and k not in table and r['kind']==kind and r['snapshot']=='trained_calibrated'
            assert type(r['ids']) is list and all(type(i) is int and 0<=i<=50256 for i in r['ids'])
            typed(r['cue_input'],'<f4',(64,));typed(r['input'],'<f4',(64,));v,num=full_row(r,t,k[-1].startswith(('cal_','broad_')));mass+=v;local+=num;attempts+=1;table[k]=r
        assert set(table)==expected
        for source in ar['probe_subjects']:
            for ctx in CONTEXTS:
                group=[table[source,ctx,mode] for mode in MODES];first=group[0]
                assert all(v['cue']==first['cue'] and v['ids']==first['ids'] and v['resolved']==first['resolved'] and v['cue_input']['sha256']==first['cue_input']['sha256'] for v in group)
    assert 784+attempts*8==1808
    return dict(attempts=attempts,full_physical_frames=attempts*8,tonic_mass=mass,local_receipts=local)

def evaluate(doc):
    c=doc['capture'];structure=structural(c);m=c['manifest'];seed=m['seed'];body,_,anchors,subjects,_,_=world(seed);mem=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    assert mem.generation==m['memory256'] and large.generation==m['memory512'] and c['physical_ticks']==1808 and m['protocol']=='Y405-expanded-source-v1' and c['rollback_exact'] and c['no_native_training']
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
    out={};all_rows={};candidate_prototypes={k:{ctx:{} for ctx in CONTEXTS} for k in ('keyed','cal_keyed','broad_keyed')}
    assert len(ac['read'])==48 and len(ac['prototypes'])==48
    references={(r['kind'],r['source'],r['context']):r for r in ac['prototypes']+ac['read'] if r['mode']=='keyed'};assert len(references)==8
    fit_schedules={s:np.array([[int(unpack(z['lanes']['spikes'])[i].sum()) for i in range(2)] for z in references['prototype',s,'A']['rows']],dtype=int) for s in ac['probe_subjects']}
    budgets={s:conservative(np.stack([v for k,v in fit_schedules.items() if k!=s])).tolist() for s in ac['probe_subjects']};assert budgets==ac['budgets']
    fit_profiles={}
    for i,r in enumerate(ac['fit_rows']):
        s=r['source'];actual=route.route(r['ids']);assert actual is not None and actual[0]==key(s,'A') and tuple(r['resolved']['key'])==actual[0] and r['resolved']['proof']==actual[1] and canonical(r['resolved']['pins'])==canonical(actual[2])
        cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float);np.testing.assert_allclose(x,interact(cue,address(key(s,'A')),.75),atol=2e-6,rtol=0.)
        assert r['drive']==[drive(seed,'factor',s,'A',j) for j in range(2)]
        schedule=np.array([[int(unpack(z['lanes']['spikes'])[j].sum()) for j in range(2)] for z in r['rows']],dtype=int);fit_profiles[s,i%2]=schedule
        if i%2==0 and s in ac['probe_subjects']:
            ref=references['prototype',s,'A'];assert r['rows']==ref['rows'] and r['cue_input']==ref['cue_input'] and r['input']==ref['input']
    assert len(fit_profiles)==32
    broad={s:conservative(np.stack([v for (k,i),v in fit_profiles.items() if k!=s])).tolist() for s in ac['probe_subjects']};assert broad==ac['broad_budgets']
    def target_for(mode,s):return broad[s] if mode.startswith('broad_') else budgets[s]
    strict_count=0;strict_admitted=0
    for r in ac['prototypes']+ac['read']:
        s,ctx,mode,ss,kind=(r[k] for k in ('source','context','mode','snapshot','kind'))
        assert s in ac['probe_subjects'] and ctx in CONTEXTS and mode in MODES and ss in STATES and kind in ('prototype','held')
        idx=(ss,s,ctx,mode);assert kind=='prototype' or idx not in all_rows
        actual=route.route(r['ids']);assert actual is not None and actual[0]==key(s,ctx) and tuple(r['resolved']['key'])==actual[0] and r['resolved']['proof']==actual[1] and canonical(r['resolved']['pins'])==canonical(actual[2])
        cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float)
        if mode in ('stock','zero','cal_zero','broad_zero'):
            np.testing.assert_array_equal(x,cue if mode=='stock' else np.zeros_like(cue));assert r['drive'] is None and r['drive_source'] is None
        else:
            chosen=ac['probe_subjects'][(ac['probe_subjects'].index(s)+1)%4] if mode in ('shuffled','cal_wrong','broad_wrong') else s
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
                if mode.startswith(('cal_','broad_')):
                    strict_count+=1;strict_admitted+=int(strict_local(z,i,'y395',int(target_for(mode,s)[ti][i])))
                    rec=z['local_receipts'][str(i)];target_count=int(target_for(mode,s)[ti][i]);assert rec['target']==target_count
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
            if mode in candidate_prototypes:candidate_prototypes[mode][ctx][s]=f
            continue
        y=target(factual(body,_probe(key(s,ctx))).paired);pred=None;wrong=None
        if f['basal'] is not None:
            if ctx=='A':pred=f['basal']@N
            else:
                x=unit(f['basal']+D[ctx]);v,_=normalize(x,N,Q) if x is not None else (None,None)
                if v is not None:
                    pred=project(transform(v,T[ctx]));wrong=project(transform(v,T['E' if ctx=='D' else 'D']))
        all_rows[idx]=(r,f,y,pred,wrong)
    assert all(len(v)==4 for fam in candidate_prototypes.values() for v in fam.values())
    def classify(f,kind,mode,ctx):
        if f is None:return None
        fam='broad_keyed' if mode.startswith('broad_') else 'cal_keyed' if mode.startswith('cal_') else 'keyed'
        cand=sorted(((float(f@fs[kind]),s) for s,fs in candidate_prototypes[fam][ctx].items() if fs[kind] is not None),reverse=True)
        return cand[0][1] if len(cand)>1 and cand[0][0]-cand[1][0]>1e-12 else None
    local={};primary={}
    ss=STATES[0]
    for ctx in CONTEXTS:
        out[ctx]={};local[ctx]={}
        for mode in MODES:
            rr=[v for idx,v in all_rows.items() if idx[0]==ss and idx[2]==ctx and idx[3]==mode];assert len(rr)==4
            hits=[v for v in rr if v[0]['first'] is not None];valid=[v for v in rr if v[3] is not None];present=absent=tp=tn=complete=0;ys0=[];ps0=[];wrong=[]
            for r,f,y,p,w in rr:
                truth=y.reshape(-1,4)[:,0]>0;present+=int(truth.sum());absent+=int((~truth).sum())
                if p is not None:
                    mask=p.reshape(-1,4)[:,0]>=.5;tp+=int(np.sum(mask&truth));tn+=int(np.sum(~mask&~truth));complete+=int(np.array_equal(mask,truth));ys0.append(y);ps0.append(p)
                    if w is not None:wrong.append(float(np.mean((w-y)**2)))
            identity={k:sum(classify(f[k],k,mode,ctx)==r['source'] for r,f,y,p,w in rr) for k in ('basal','mesh','spikes','voltage','margin','v_d','temporal_mesh','temporal_spikes','temporal_margin')}
            out[ctx][mode]=dict(attempts=4,events_present=len(hits),valid_m=len(valid),mse=None if not valid else float(np.mean((np.stack(ys0)-np.stack(ps0))**2)),wrong_order_mse=None if not wrong else float(np.mean(wrong)),all_attempt_mask_balanced_accuracy=(tp/present+tn/absent)/2,complete_mask=complete,identity=identity,spikes=sum(int(unpack(z['lanes']['spikes']).sum()) for v in rr for z in v[0]['rows']))
            rows=[r for r in ac['read']+ac['prototypes'] if r['mode']==mode and r['context']==ctx]
            receipts=[v for r in rows for z in r['rows'] for v in z['local_receipts'].values()]
            zones=matched=0
            if mode.startswith(('cal_','broad_')):
                for r in rows:
                    for ti,z in enumerate(r['rows']):
                        for i in range(2):zones+=1;matched+=int(int(unpack(z['lanes']['spikes'])[i].sum())==target_for(mode,r['source'])[ti][i])
            local[ctx][mode]=dict(receipts=len(receipts),matched_reference_zones=matched,reference_zones=zones,refused=sum(not v['admitted'] for v in receipts))
        for s in ac['probe_subjects']:
            for modes in (('keyed','shuffled'),('cal_keyed','cal_wrong'),('cal_keyed','cal_sham'),('broad_keyed','broad_wrong'),('broad_keyed','broad_sham')):
                a=all_rows[ss,s,ctx,modes[0]][0];b=all_rows[ss,s,ctx,modes[1]][0];assert a['configured_mass']==b['configured_mass'];np.testing.assert_allclose(np.linalg.norm(unpack(a['input'])),np.linalg.norm(unpack(b['input'])),atol=2e-6,rtol=0.)
        d=out[ctx];primary={}
        for prefix in ('cal_','broad_'):
            pk=prefix+'keyed';gate={k:d[pk]['identity'][k]>max(d['keyed']['identity'][k],d[prefix+'sham']['identity'][k],d[prefix+'wrong']['identity'][k],d[prefix+'zero']['identity'][k]) for k in ('temporal_mesh','temporal_spikes')}
            gate['same_reference']=all(v['matched_reference_zones']==v['reference_zones'] and not v['refused'] for m,v in local[ctx].items() if m.startswith(prefix))
            target_budgets=budgets if prefix=='cal_' else broad
            gate['held_total_budget']=all(sum(target_budgets[r['source']][i][j] for i in range(8) for j in range(2))<=sum(int(unpack(z['lanes']['spikes']).sum()) for z in r['rows']) for r in ac['read'] if r['mode']=='keyed')
            primary[prefix[:-1]]=gate
        primary['broad_vs_narrow_noninferior']=all(d['broad_keyed']['identity'][k]>=d['cal_keyed']['identity'][k] for k in ('temporal_mesh','temporal_spikes'))

    return dict(seed=seed,physical_ticks=1808,matched_attempts=48,prototype_attempts=48,fit_attempts=32,route_controls=len(ac['route_controls']),source_updates=len(xs),exact_operator_coordinates=M.size+N.size,all_attempts=out,downstream_primary=primary,local_receipts=local,strict_local_replay=dict(checked=strict_count,admitted=strict_admitted,refused=strict_count-strict_admitted),qualified_diagnostic=True,structural=structure)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(x.read_text())) for x in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(res,indent=2))
if __name__=='__main__':main()
