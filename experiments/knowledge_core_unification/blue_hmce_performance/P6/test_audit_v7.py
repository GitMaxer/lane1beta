"""Synthetic audit fixtures only: pure source geometry, no native owner."""
import base64,copy,json,math,tempfile,unittest
from pathlib import Path
import numpy as np
import audit_v7 as a

def receipt(x,dtype='<f4'):
    x=np.ascontiguousarray(x,dtype=dtype);b=x.tobytes();return dict(shape=list(x.shape),dtype=x.dtype.str,sha256=a.sha(b),b64=base64.b64encode(b).decode())
def start_fixture():
    ss=a.v7.compact_inventory('kind');train=[s for s in ss if s.split in ('fit','cal')];held=[s for s in ss if s.split=='heldout'];d=a.v7.DirectionV7(enabled=True,seed=3479);g=d.enroll(train);cases=[]
    mapping={'metal':11,'wood':22,'stone':33}
    for i,s in enumerate(ss):
        t=a.cross.teacher(s.raw,unknown_ref=s.category=='unknown_ref_geometry');ids=[100+i,11,22,33];out=[]if t.response is None else[mapping[t.response]]
        cases.append(dict(key=s.source_id,prompt=s.prompt,prompt_ids=ids,raw_sha=s.digest,source_key=repr(a.v7.gate_key(s)),teacher=a.jround(t.__dict__),response=t.response,response_ids=out,split='train'if s in train else'heldout',category=s.category,source_split=s.split,template=s.template,phase='B'))
    rep=[s.source_id for i,s in enumerate(train)if i%12>=8];preheld=[s.source_id for s in held if s.category=='known_relation_paraphrase']
    return dict(stage='start',seed=3479,pins=a.PINS,arms=a.ARMS,cases=cases,direction_gate=a.jround(g),pre_inventory=rep+preheld,post_inventory=rep+[s.source_id for s in held],owner='synthetic-initial',W='synthetic-W')
def fake_write(arm,i,row):
    k=arm.schedule(1)[i];m=arm.inv['metadata'][k];key=a.route_key(arm.inv,k,arm.gmode);n=len(arm.rows);new=row==n;q=receipt(np.eye(1,64)[0]);arm.preps[1,i]=dict(query_sha=q['sha256'])
    rs=[r.copy()for r in arm.rows]
    if new:rs.append({key})
    else:rs[row].add(key)
    r=dict(stage='relation_write',source=k,source_key=m['route_key'],route_key=key,raw_sha=m['raw_sha'],eligible=a.eligible(arm.rows,key,arm.gmode),row=row,new=new,cross_route_merge=len(rs[row])>1,bank_before='bank'+str(i),bank_after='bank'+str(i+1),side_before=a.side_digest(arm.rows),side_after=a.side_digest(rs),query_sha=q['sha256'],actual_stimulus_ids=m['prompt_ids'][:-1])
    ca3=dict(wave=1,lesson=i,key=k,q=q,pole_after=q,sdr_after=receipt(np.zeros(2048)),n_before=n,n_after=len(rs),selected=row,stimulus_ids=r['actual_stimulus_ids'],response_content_ids=[m['target_id']],bank_before='p'+str(i),bank_after='p'+str(i+1),gain=.3)
    return r,ca3,dict(source=k,row=row,status='trace')

class TestV7Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.start=start_fixture();cls.inv=a.source_inventory(cls.start)
    def test_inventory_and_visible_novelty(self):
        z=self.inv['category_summary'];self.assertEqual(z['new_verified_attribute_kind']['queried_value_novel'],2);self.assertEqual(z['unknown_ref_geometry']['visible_target'],0);self.assertEqual(z['known_relation_paraphrase']['known_query_key'],8)
    def test_wrong_literal_teacher_span_rejected(self):
        z=copy.deepcopy(self.start);z['cases'][0]['teacher']['source_span']=[0,4]
        with self.assertRaisesRegex(RuntimeError,'literal kind span'):a.source_inventory(z)
    def test_derangement_held_coverage(self):
        inv=self.inv;self.assertEqual(len(set(inv['derange'].values())),48)
        for k in inv['train']:self.assertNotEqual(a.route_key(inv,k,'route_sham'),a.route_key(inv,k,'keyed'))
        known=[k for k in inv['held']if inv['metadata'][k]['category']=='known_relation_paraphrase'];self.assertEqual(len(known),8)
        for k in inv['held']:
            self.assertEqual(a.route_key(inv,k,'route_sham')is not None,k in known)
    def test_stock_row_conflict_and_native_trace_join(self):
        arm=a.Arm('stock',self.start,self.inv)
        for i in range(2):
            r,c,t=fake_write(arm,i,0);arm.write(r);arm.ca3_write(c);arm.trace(t)
        self.assertEqual(len(arm.rows),1);self.assertEqual(len(arm.rows[0]),2);self.assertTrue(arm.writes[1]['new_cross_route_conflict']);self.assertEqual(len(arm.traces),2)
    def test_keyed_wrong_merge_and_read_rejected(self):
        arm=a.Arm('keyed',self.start,self.inv);r,c,t=fake_write(arm,0,0);arm.write(r);arm.ca3_write(c);arm.trace(t)
        z,_,_=fake_write(arm,1,0)
        with self.assertRaisesRegex(RuntimeError,'merge eligibility'):arm.write(z)
        k=arm.schedule(1)[1];active=dict(begin=dict(source=k));wrong=dict(source=k,eligible=1,fallback=False,authority=False,selected=0)
        with self.assertRaisesRegex(RuntimeError,'eligible/fallback'):a.check_read(wrong,active,arm.rows,self.inv,'keyed')
    def test_matched_actual_transport_and_sham(self):
        k=self.inv['train'][0];dr=self.inv['directions'][k];rng=np.random.default_rng(42);q=rng.normal(size=64);q=q/np.linalg.norm(q);q=q.astype('<f4');z=q.astype(float)/np.linalg.norm(q.astype(float));d=dr.direction.astype(float);td=d-d@z*z;td/=np.linalg.norm(td)
        for mode in ('adaptive','sham'):
            t=td.copy()
            if mode=='sham':h=np.roll(d,3);t=h-h@z*z-h@td*td;t/=np.linalg.norm(t)
            y=(np.linalg.norm(q.astype(float))*(math.cos(.25)*z+math.sin(.25)*t)).astype('<f4');rq=receipt(q);ry=receipt(y);ctl=dict(actual_angle=math.acos(a.cos(q.astype(float),y.astype(float))),norm_before=float(np.linalg.norm(q.astype(float))),norm_after=float(np.linalg.norm(y.astype(float))))
            selected=dict(indices=[0],post_transport=dict(base=rq,actual=ry,native_selected_indices=[0],control=ctl));ev=[dict(stage='ca3_cleanup',q=rq,pole=rq,top_index=0)]
            r=a.transport_audit({},selected,mode,ry,[ry],ev,dr);self.assertTrue(r['qualified']);self.assertTrue(r['base_matches_cleanup_pole'])
            if mode=='adaptive':self.assertGreater(r['tangent_cos'],.99999)
            else:self.assertLess(abs(r['tangent_cos']),2e-6)
    def test_partial_prefix_excluded(self):
        z=[self.start,dict(stage='arm_start',arm='stock',owner=self.start['owner'],clock=0)]
        with tempfile.TemporaryDirectory()as d:
            p=Path(d)/'synthetic.jsonl';p.write_text(''.join(json.dumps(x)+'\n'for x in z)+'{"stage":');r=a.load(p);s=a.summarize(r)
            self.assertEqual(s['complete_arms'],[]);self.assertEqual(s['incomplete_arm_excluded']['arm'],'stock');self.assertGreater(s['prefix']['trailing_partial_bytes'],0);self.assertEqual(s['rows'],{})
    def test_score_tamper(self):
        x=np.zeros(50257,dtype='<f4');x[3]=1;b=x.tobytes();r=dict(score_f32_b64=base64.b64encode(b).decode(),score_f32_sha256=a.sha(b),full_vocabulary_count=50257,eventful=True,winner=3)
        self.assertEqual(int(a.score(r).argmax()),3);r['score_f32_sha256']='bad'
        with self.assertRaisesRegex(RuntimeError,'score hash'):a.score(r)
if __name__=='__main__':unittest.main(verbosity=2)
