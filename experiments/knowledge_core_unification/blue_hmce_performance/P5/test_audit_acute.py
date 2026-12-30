"""Synthetic fixture only; no native owner and no use of donor rotate()."""
import base64,copy,json,math,tempfile,unittest
from pathlib import Path
import numpy as np
import audit_acute as a

def receipt(x,dtype='<f4'):
    x=np.ascontiguousarray(x,dtype=dtype);b=x.tobytes();return dict(shape=list(x.shape),dtype=x.dtype.str,sha256=a.sha(b),b64=base64.b64encode(b).decode())
def norm(x):return x/np.linalg.norm(x)
def tangent_fixture(q,d,R=None,sham=False):
    z=norm(q.astype(float));d=d.astype(float)
    if R is None:
        t=norm(d-d@z*z)
        if sham:
            h=np.roll(d,7);t=norm(h-h@z*z-h@t*t)
        y=np.linalg.norm(q.astype(float))*(math.cos(a.ANGLE)*z+math.sin(a.ANGLE)*t)
        y=y.astype('<f4');return y,dict(actual_angle=a.angle(q.astype(float),y.astype(float)),norm_before=float(np.linalg.norm(q.astype(float))),norm_after=float(np.linalg.norm(y.astype(float))))
    F=np.r_[R.astype(float),np.roll(R.astype(float),-1,axis=1)];Q,_=np.linalg.qr(F.T,mode='complete');B=Q[:,:len(F)];N=Q[:,len(F):];p=B@(B.T@z);n=N@(N.T@z);e=float(n@n);c=(math.cos(a.ANGLE)-p@p)/e
    t=N@(N.T@d);t=norm(t-(t@n)/e*n)
    if sham:
        h=N@(N.T@np.roll(d,7));t=norm(h-(h@n)/e*n-(h@t)*t)
    y=(np.linalg.norm(q.astype(float))*(p+c*n+math.sqrt(1-c*c)*math.sqrt(e)*t)).astype('<f4');f=F@(y.astype(float)-q.astype(float));bound=2e-6*max(1.,np.linalg.norm(q.astype(float))*np.linalg.norm(F,axis=1).max())
    ctl=dict(requested_angle=a.ANGLE,rank=len(F),null_width=64-len(F),null_energy=e,sham=sham,motor=True,status='qualified',actual_angle=a.angle(q.astype(float),y.astype(float)),max_router_drift=float(abs(f).max()),max_allowed_drift=float(bound),norm_before=float(np.linalg.norm(q.astype(float))),norm_after=float(np.linalg.norm(y.astype(float))),router_score_before=(F@q.astype(float)).tolist(),router_score_after=(F@y.astype(float)).tolist())
    return y,ctl

def fake_frame(tick,q,prep,position):
    active=[0,2];w=np.array([.5,0,.5,0]);sp=np.zeros((4,1,256));sp[0,0,0]=int(not prep);wi=np.full((1,256),-1);fi=np.full((1,256),-2)
    if not prep:wi[0,0]=0;fi[0,0]=0
    return dict(stage='physical',tick=tick,before=tick-1,prep=prep,position=position,active=active,input=receipt(norm(q)),router=receipt(norm(q)[None,:]),weights=receipt(w),spikes=receipt(sp),mesh=receipt(np.zeros((1,256))),winner=receipt(wi,'<i8'),final=receipt(fi,'<i8'))

def fixture(arms=a.ARMS,terminal=True):
    rng=np.random.default_rng(92);R=rng.normal(size=(4,64)).astype('<f4');theta=np.zeros(4,dtype='<f4');trained=dict(stage='trained_state',owner='trained',W='trainedW',tick=320,router=receipt(R),theta=receipt(theta));cases=[];sources=[]
    for i,ids in enumerate((('Clara','Oscar'),('Oscar','Clara'))):
        src=a.p4.s.source_event('k'+str(i),'train','A',0,*ids,'sender');d=norm(rng.normal(size=64));q=norm(rng.normal(size=64)).astype('<f4');cases.append(dict(key=src.source_id,prompt=src.prompt,raw_sha=src.digest,split=src.split,phase=src.phase,template=src.template));sources.append((src,d,q))
    data=[dict(stage='start',seed=42,arms=a.ARMS,cases=cases,pins=a.PINS,eval_inventory=[s.source_id for s,d,q in sources],owner='initial',W='initialW'),dict(stage='dose_summary',mode='stock',wave=1,physical_ticks=320,lessons=32,scored=64),trained]
    for arm in arms:
        for src,d,q in sources:
            raw=receipt(q);direction=receipt(d);post=None;y=q
            if arm!='stock':
                y,ctl=tangent_fixture(q,d,R if arm.startswith('null_')else None,arm.endswith('sham'));ctl.update(direction_source='literal_both_participants',transport_direction=direction)
                if arm.startswith('null_'):ctl.update(router=trained['router'],theta=trained['theta'])
                post=dict(status='source_post_transport',base=raw,actual=receipt(y),native_indices=[0],resonances=[1.],control=ctl)
            actual=receipt(y);geo=[dict(stage='hmce_begin',source=src.source_id,grammar_parsed=True,raw_sha=src.digest,geometry=None if arm=='stock'else dict(joint_direction=direction)),dict(stage='hmce_cleanup',source=src.source_id,raw=raw,actual=raw,selected=raw,top_index=0,no_match=False,resonance=1.),dict(stage='hmce_selected',source=src.source_id,selected_query=actual,poles=[actual],indices=[0],resonances=[1.],cleanup_calls=1,post_transport=post)]
            ev=[dict(stage='raw_query',prompt=src.prompt,vector=raw),dict(stage='ca3_cleanup',q=raw,pole=raw,top_index=0,no_match=False),dict(stage='preparation',q=actual,poles=[actual]),fake_frame(321,y,True,None),fake_frame(322,np.roll(y,1),True,None),dict(stage='selected_query',q=actual,poles=[actual],indices=[0],resonances=[1.]),fake_frame(323,y,False,0),dict(stage='decoder_component',pos=0,read=receipt(np.ones(516)),q=actual,presented=actual)]
            score=np.zeros(50257,dtype='<f4');score[7]=1.;b=score.tobytes();ranks=[dict(position=0,eventful=True,winner=7,feature_sha256='separate-feature',score_f32_sha256=a.sha(b),score_f32_b64=base64.b64encode(b).decode(),full_vocabulary_count=50257)]
            data.append(dict(stage='panel',tag='acute',arm=arm,mode='stock'if arm=='stock'else 'post_sham'if arm.endswith('sham')else 'post_adaptive',key=src.source_id,split=src.split,owner_after='trained',W_after='trainedW',events=ev,geometry=geo,actual=dict(physical_ticks=3,learned_eos=False,immediate_eos=False),receipts=[dict(position=0,eventful=True,status='eventful',physical_frame_ticks=[323],windows=[dict(frame_ticks=[323])])],ranks=ranks,exact=False))
        data.append(dict(stage='arm_terminal',arm=arm,owner='trained',W='trainedW',tick=320))
    if terminal:data.append(dict(stage='terminal',status='COMPLETE',train_ticks=320,owner='trained',W='trainedW'))
    return data

def execute(items,tail='',expected=2):
    with tempfile.TemporaryDirectory()as d:
        p=Path(d)/'synthetic.jsonl';p.write_text(''.join(json.dumps(x)+'\n'for x in items)+tail)
        return a.load(p,expected_n=expected,strict_seed=False)

class TestAudit(unittest.TestCase):
    def test_synthetic_complete_all_arms(self):
        d=execute(fixture());r=a.summarize(d);self.assertEqual(d['complete'],list(a.ARMS));self.assertFalse(r['genuine_native']);self.assertEqual(r['matched_family_tangent']['null']['n'],2);self.assertEqual(r['matched_family_tangent']['global']['n'],2)
        self.assertEqual(r['exact_stock_selected_parity']['null_adaptive'],2);self.assertEqual(r['per_arm']['null_adaptive']['live_router_equal'],2)
        self.assertTrue(all(x['certificate']['combined_drift']<=x['certificate']['max_allowed']for x in r['rows']['null_sham']))
    def test_prefix_excludes_partial_arm_and_line(self):
        z=fixture(arms=a.ARMS[:2],terminal=False);z=z[:-1];d=execute(z,'{"stage":');self.assertEqual(d['complete'],['stock']);self.assertEqual(d['excluded'],[dict(arm='global_adaptive',n=2)]);self.assertGreater(d['prefix']['trailing_partial_bytes'],0);self.assertEqual(list(a.summarize(d)['rows']),['stock'])
    def test_tampered_score_rejected(self):
        z=fixture(arms=('stock',),terminal=False);next(x for x in z if x['stage']=='panel')['ranks'][0]['score_f32_sha256']='bad'
        with self.assertRaisesRegex(RuntimeError,'score raw SHA'):execute(z)
    def test_wrong_owner_restore_rejected(self):
        z=fixture(arms=('stock',),terminal=False);z[-1]['tick']=321
        with self.assertRaisesRegex(RuntimeError,'restore'):execute(z)
    def test_drift_tamper_rejected(self):
        z=fixture(arms=a.ARMS[:4],terminal=False);r=next(x for x in z if x['stage']=='panel'and x['arm']=='null_adaptive');r['geometry'][-1]['post_transport']['control']['max_router_drift']=0.2
        with self.assertRaisesRegex(RuntimeError,'reported numeric certificate parity'):execute(z)
    def test_actual_infeasible_passthrough(self):
        q=np.zeros(64,dtype='<f4');q[0]=1;R=np.eye(64,dtype='<f4')[:4];ctl=dict(status='infeasible_fixed_angle',requested_angle=.35,rank=5,null_width=59,null_energy=0.,sham=False,motor=True,actual_angle=0.,max_router_drift=0.)
        c=a.certify(receipt(q),receipt(q),ctl,receipt(R),receipt(np.zeros(4)),'null_adaptive');self.assertFalse(c['qualified']);self.assertFalse(c['feasible'])
        y=q.copy();y[1]=.1
        with self.assertRaisesRegex(RuntimeError,'exact passthrough'):a.certify(receipt(q),receipt(y),ctl,receipt(R),receipt(np.zeros(4)),'null_adaptive')
if __name__=='__main__':unittest.main(verbosity=2)
