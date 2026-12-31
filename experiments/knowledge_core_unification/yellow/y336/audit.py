"""Independent actual comparator feedback and source identity audit."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y295.native import unpack,QUERIES
from ..y313.audit import independent_address,mix,cos
from ..y327.audit import independent_selected
from .native import SEEDS,ARMS,TRAIN,HELD

def q90(x):
    a=sorted(x);i=.9*(len(a)-1);j=int(i);return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];assert seed in SEEDS and c['physical_ticks']==1168 and c['calibration_ticks']==16 and c['rollback_exact'] and c['no_native_training'] and m['protocol']=='Y336-v1' and m['only_theta']
    w=world(seed+20000,12);a=Memory.acquire(w.body,('sense',),width=256,seed=seed);b=Memory.acquire(w.body,('sense',),width=512,seed=seed)
    assert a.generation==m['memory256'] and b.generation==m['memory512']
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist();anchors=names[:4];subjects=names[4:];assert anchors==m['anchors'] and subjects==m['subjects'];truth=m['truth']
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(a,key);assert (p,pins)==qualified(b,key)
        assert tuple(truth[s]['key'])==key and truth[s]['proof']==p and canonical(pins)==canonical(truth[s]['pins']);np.testing.assert_array_equal(independent_address(key,None),truth[s]['address'])
    obs={};ticks=checks=0;feedback_counts={};max_delta=0.;bound_clips=0
    def validate(r,s,t,arm,chosen,clock,previous,theta,cal=False):
        nonlocal ticks,checks,max_delta,bound_clips
        assert r['source']==s and r['address_source']==chosen and r['cue']==t.format(s)
        assert canonical(r['pins'])==canonical(truth[s]['pins']) and canonical(r['address_pins'])==canonical(truth[chosen]['pins'])
        if not cal:assert r['proof']==truth[s]['proof']
        cue=unpack(r['cue_input']).astype(float);x=unpack(r['input']).astype(float);expected=mix(cue,independent_address(truth[s]['key'],None));np.testing.assert_allclose(x,expected.astype('<f4').astype(float),atol=2e-6,rtol=0.);checks+=64
        k=(s,t);v=(r['ids'],r['cue_input']['sha256'],r['input']['sha256'])
        if k in obs:assert obs[k]==v
        else:obs[k]=v
        salt=(TRAIN+HELD).index(t) if arm=='sham' else None;drive=None if cal or arm=='off' else [independent_selected(truth[chosen]['key'],i,salt) for i in range(2)]
        assert r['drive']==drive
        first=None;frames=r['rows'];assert len(frames)==(4 if cal else 8)
        enabled=not cal and arm!='static'
        for i,z in enumerate(frames):
            assert z['tick']==clock+1+i;raw=unpack(z['raw']);q=unpack(z['sources']);assert raw.shape==q.shape==(128,) and np.all((q>=-2)&(q<=1));assert np.array_equal(q==-1,raw==0) and np.count_nonzero(q>=0)==z['current_events']
            lanes={k:unpack(v) for k,v in z['lanes'].items()};assert all(v.shape==(2,128) and np.isfinite(v).all() for v in lanes.values())
            fb=z['feedback'];assert fb['enabled']==enabled
            before=unpack(fb['before']);after=unpack(fb['after']);after_native=unpack(fb['after_native']);assert before.shape==after.shape==after_native.shape==(2,128)
            if theta is not None:np.testing.assert_array_equal(before,theta)
            request=np.clip(.25*np.asarray(previous),-.25,.25) if enabled else np.zeros(2);np.testing.assert_allclose(fb['requested'],request,atol=1e-12,rtol=0.)
            exp=before.copy()
            for cid in range(2):
                lo,hi=fb['bounds'][cid];assert lo<hi
                if enabled:
                    proposed=before[cid]+np.float32(request[cid]);exp[cid]=np.clip(proposed,np.float32(lo),np.float32(hi));bound_clips+=int(np.sum(proposed!=exp[cid]))
            np.testing.assert_array_equal(after,exp)
            max_delta=max(max_delta,float(np.max(abs(after-before))))
            if enabled:feedback_counts[arm]=feedback_counts.get(arm,0)+int(np.count_nonzero(request))
            previous=[0.,0.]
            for cid in z['active']:
                gap=(lanes['voltage'][cid]-lanes['threshold'][cid])[lanes['refractory'][cid]<=0].astype(float)
                if len(gap):previous[cid]=q90(gap)
            np.testing.assert_allclose(fb['previous_gap_next'],previous,atol=1e-12,rtol=0.)
            theta=after_native
            if z['current_events'] and first is None:first=i
        assert first==r['first'];ticks+=len(frames);return previous,theta
    gaps=[[],[]];basals=[[],[]];base_theta=unpack(m['cal'][0]['rows'][0]['feedback']['before'])
    for s,r in zip(anchors,m['cal'],strict=True):
        validate(r,s,QUERIES[0],'off',s,m['clock'][1],[0.,0.],base_theta,True);assert r['first'] is not None
        z=r['rows'][r['first']];v=unpack(z['lanes']['voltage']);th=unpack(z['lanes']['threshold']);refr=unpack(z['lanes']['refractory'])
        for cid in z['active']:
            gaps[cid].extend((v[cid]-th[cid])[refr[cid]<=0].astype(float).tolist());basals[cid].extend(unpack(z['lanes']['basal'])[cid][refr[cid]<=0].astype(float).tolist())
    shifts=np.clip([q90(g) for g in gaps],0.,8.).astype('<f4');np.testing.assert_array_equal(shifts,m['shifts']);amp=np.minimum(1.,.1*np.array([np.median(x) for x in basals])).astype('<f4');np.testing.assert_array_equal(amp,m['amplitudes']);assert m['eligible_counts']==list(map(len,gaps))
    result={};missing={}
    def feat(r,l,window):
        if r['first'] is None:return None
        def v(z):
            if l=='mesh':return unpack(z['raw']).astype(float)
            if l=='gap':return (unpack(z['lanes']['voltage']).astype(float)-unpack(z['lanes']['threshold']).astype(float)).reshape(-1)
            return unpack(z['lanes'][l]).astype(float).reshape(-1)
        return v(r['rows'][r['first']]) if window=='first' else np.concatenate([v(z) for z in r['rows']])
    def score(train,reads,l,window):
        protos={}
        for r in train:
            f=feat(r,l,window)
            if f is not None:protos.setdefault(r['source'],[]).append(f)
        decisions=[]
        for r in reads:
            f=feat(r,l,window);pred=None
            if f is not None and len(protos)==len(subjects):
                rank=[]
                for s,vs in protos.items():
                    vals=[cos(f,v) for v in vs];valid=[v for v in vals if v is not None]
                    if valid:rank.append((max(valid),s))
                if len(rank)==len(subjects):
                    rank.sort(reverse=True);pred=rank[0][1] if rank[0][0]-rank[1][0]>1e-10 else None
            decisions.append(dict(expected=r['address_source'],lexical=r['source'],predicted=pred))
        return dict(matches=sum(v['expected']==v['predicted'] for v in decisions),original_matches=sum(v['lexical']==v['predicted'] for v in decisions),refused=sum(v['predicted'] is None for v in decisions),decisions=decisions)
    for arm,ac in c['arms'].items():
        clock=m['clock'][1];previous=[0.,0.];theta=base_theta+shifts[:,None];expected=[(s,t) for s in subjects for t in TRAIN];assert len(ac['training'])==len(expected)
        for r,(s,t) in zip(ac['training'],expected,strict=True):
            previous,theta=validate(r,s,t,arm,s,clock,previous,theta);clock+=8
        np.testing.assert_allclose(ac['previous'],previous,atol=1e-12,rtol=0.)
        expected=[(s,t) for s in subjects for t in HELD];assert len(ac['read'])==len(expected)
        for r,(s,t) in zip(ac['read'],expected,strict=True):validate(r,s,t,arm,s,clock,previous,theta)
        if arm=='address':
            assert len(ac['swap'])==len(expected)
            for r,(s,t) in zip(ac['swap'],expected,strict=True):validate(r,s,t,arm,subjects[(subjects.index(s)+1)%len(subjects)],clock,previous,theta)
        else:assert not ac['swap']
        missing[arm]=sum(r['first'] is None for k in ('training','read','swap') for r in ac[k])
        result[arm]={k:{l:{window:score(ac['training'],ac[k],l,window) for window in ('first','full')} for l in ('mesh','spikes','gap','basal')} for k in ('read','swap') if ac[k]}
    assert set(result)==set(ARMS) and ticks==1168
    s=result['address']['read']['mesh']['first'];swap=result['address']['swap']['mesh']['first']
    gate=not any(missing.values()) and s['matches']>=12 and all(s['matches']>result[a]['read']['mesh']['first']['matches'] for a in ('static','off','sham')) and swap['matches']>=9 and swap['matches']>swap['original_matches']
    return dict(seed=seed,physical_ticks=ticks,input_coordinates=checks,physical_missing=missing,feedback_updates=feedback_counts,max_actual_theta_delta=max_delta,bound_clips=bound_clips,scores=result,qualified=gate)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print([(v['seed'],v['qualified'],[(k,z['read']['mesh']['first']['matches'],z['read']['spikes']['first']['matches']) for k,z in v['scores'].items()],v['scores']['address']['swap']['mesh']['first']['matches']) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
