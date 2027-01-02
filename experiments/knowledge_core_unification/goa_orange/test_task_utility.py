import unittest
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import EVENT,QUERY,LABELS,encode
from .cross_space import RegionSpec,_SIMPLEX
from .task_utility_hkb import *
from .benchmark_task_utility import ACTIONS,logs,questions,law_params,effect
from .task_utility_orientation import fit_utility,choose_action

def pkt(ctx,left,role):
    predicate,fr,to=role
    return encode(dict(version=QUERY,scope='task-experiment',context=ctx,time=1,provenance='controlled-randomized-fixture',cue64=[0.]*64,micro={},uncertain=False,orientations=[dict(predicate=predicate,from_role=fr,to_role=to,identity=left,confidence=.9)]))

def obs(ctx,left,right,role,coord,group,source,revision=0):
    v=np.asarray(coord).reshape(-1,2);w=v@_SIMPLEX.T+1/3;assert np.all((w>=0)&(w<=1))
    return encode(dict(version=EVENT,origin='external',source=source,revision=revision,group=group,event=source.rsplit(':',1)[0],scope='task-experiment',context=ctx,time=1,predicate=role[0],left=left,right=right,present=True,before={},after={k:list(map(float,a))for k,a in zip(LABELS,w)},intervals={}))

def fixture(seed=41,nfit=8,ncal=6,regime='rotation'):
    # Two local regions with independent actual witness-groups. Shared current
    # candidate catalog describes allowed interventions, never observed outcomes.
    train=[];cal=[];queries=[];entities=[];all_data={}
    for region in(0,1):
        F=logs(seed,region,regime,tuple(range(6)),n_per=nfit);C=logs(seed,region,regime,tuple(range(6,9)),n_per=ncal)
        rr=np.concatenate([np.column_stack((v['x'],v['a'],v['g'],v['delta'],v['y'],np.zeros(len(v['y']))))for v in(F,C)])
        ai=np.concatenate((F['ai'],C['ai']));gg=np.concatenate((F['groups'],C['groups']));n=len(F['y']);train.append((rr,ai,gg,n))
        for i in range(len(rr)):entities.extend((f'r{region}-trial{i}',f'r{region}-record{i}'))
        Q=questions(seed,region,regime)[4];x,g=Q[2][:6],Q[3][:6];queries.append((x,g))
        for i in range(len(x)):entities.extend((f'r{region}-query{i}',f'r{region}-state{i}'))
    for i in range(len(ACTIONS)):entities.extend((f'catalog{i}',f'action{i}'))
    roles={r[0]:(r[1],r[2])for r in(RECORD,ASSIGN,CATALOG,STATE)}
    b=KnowledgeBody(f'task-utility-{seed}'if regime=='rotation'else f'task-utility-{seed}-{regime}',tuple(entities),roles);cp=[]
    for i,a in enumerate(ACTIONS):
        for j in range(2):b.write(obs('catalog',f'catalog{i}',f'action{i}',CATALOG,.2*a,f'catalog-group{i}:{j}',f'catalog{i}:{j}'))
        cp.append(pkt('catalog',f'catalog{i}',CATALOG))
    cs=RegionSpec('catalog','task-experiment','catalog',1,tuple(LABELS[:1]),tuple(cp));worlds=[]
    for region,(rr,ai,gg,n)in enumerate(train):
        ctx=f'region{region}';refs=[];rp=[];ap=[]
        for i,(row,k,group)in enumerate(zip(rr,ai,gg,strict=True)):
            trial=f'r{region}-trial{i}';record=f'r{region}-record{i}'
            for j in range(2):
                gid=f'r{region}-actor{group}:{j}'
                b.write(obs(ctx,trial,record,RECORD,row*SCALE,gid,f'{trial}-record:{j}'));b.write(obs(ctx,trial,f'action{k}',ASSIGN,.2*row[2:4],gid,f'{trial}-assignment:{j}'))
            p=pkt(ctx,trial,RECORD);q=pkt(ctx,trial,ASSIGN);rp.append(p);ap.append(q);refs.append(TrialRef(p,q,int(group)))
        qr=[];x,g=queries[region]
        for i,(xx,ggg)in enumerate(zip(x,g,strict=True)):
            query=f'r{region}-query{i}';state=f'r{region}-state{i}'
            for j in range(2):b.write(obs(ctx,query,state,STATE,.1*np.r_[xx,ggg],f'r{region}-held{i}:{j}',f'{query}:{j}'))
            qr.append(ChoiceRef(pkt(ctx,query,STATE),tuple(cp)))
        specs=(RegionSpec(f'r{region}-record','task-experiment',ctx,1,tuple(LABELS[:5]),tuple(rp)),RegionSpec(f'r{region}-assignment','task-experiment',ctx,1,tuple(LABELS[:1]),tuple(ap)),cs)
        worlds.append((specs,tuple(refs[:n]),tuple(refs[n:]),tuple(qr),rr,ai,gg))
    return b,tuple(worlds)

class UtilityTests(unittest.TestCase):
    def test_numeric_randomized_utility_and_equal_budget(self):
        F=logs(42,0,'rotation',tuple(range(6)));r=fit_utility(*(F[v]for v in('x','a','g','y','groups')),'rotor');d=fit_utility(*(F[v]for v in('x','a','g','y','groups')),'direct_const');self.assertEqual(r.model_bytes,d.model_bytes)
        x=np.array([[.5,.5]]);g=np.array([[1.,0.]]);i,s=choose_action(r,x,g,ACTIONS);self.assertEqual(s.shape,(1,8));self.assertFalse(r.execution_permitted)
    def test_actual_current_local_revision_and_cold(self):
        b,w=fixture();p=[]
        for s,f,c,q,rr,ai,gg in w:
            a=acquire_utility(b,s,f,c);self.assertEqual(a.status,'numeric_utility_model_only');p.append(a.proof)
        raw=b.dumps();old=[choose_utility_current(b,p[i],w[i][3][0])for i in(0,1)];self.assertTrue(all(v.status=='numeric_choice_only' for v in old));self.assertEqual(old,[choose_utility_current(KnowledgeBody.loads(raw),p[i],w[i][3][0])for i in(0,1)]);self.assertEqual(raw,b.dumps())
        self.assertEqual(len(old[0].action_ids),8);self.assertTrue(all(r[3]in (STATE[0],CATALOG[0])for r in old[0].source_roles))
        s,f,c,q,rr,ai,gg=w[0];b.write(obs('region0','r0-trial0','r0-record0',RECORD,rr[0]*SCALE,f'r0-actor{gg[0]}:0','r0-trial0-record:0',revision=1),expected_prior=0)
        self.assertEqual(choose_utility_current(b,p[0],q[0]).status,'stale_local_support');self.assertEqual(choose_utility_current(b,p[1],w[1][3][0]),old[1])
    def test_assignment_binding_and_foreign_action_refusal(self):
        b,w=fixture();s,f,c,q,rr,ai,gg=w[0];p=acquire_utility(b,s,f,c).proof
        bad=(replace(f[0],assignment=f[1].assignment),*f[1:]);self.assertEqual(acquire_utility(b,s,bad,c).status,'invalid_scope')
        badq=replace(q[0],candidates=(pkt('catalog','unlisted',CATALOG),*q[0].candidates[1:]));self.assertEqual(choose_utility_current(b,p,badq).status,'invalid_query_or_scope')
        self.assertEqual(choose_utility_current(b,replace(p,model_sha='0'*64),q[0]).status,'forged_or_changed_model')
        for j in(0,1):b.revoke(_receipt(b._active[f'r0-trial0-assignment:{j}'][0]))
        self.assertEqual(acquire_utility(b,s,f,c).status,'invalid_or_unobserved_assignment_support')
    def test_explicit_old_choice_guard(self):
        from .task_utility_orientation import UtilityModel,protect_choices
        x=np.array([[0.,0.],[.5,.5]]);g=np.array([[1.,0.],[0.,1.]]);old=UtilityModel('rotor',np.array([0.,0.,0.,1.]));new=UtilityModel('rotor',np.array([np.pi,0.,0.,1.]))
        guard,fraction=protect_choices(old,new,x,g,ACTIONS)
        self.assertLess(fraction,1.);np.testing.assert_array_equal(choose_action(old,x,g,ACTIONS)[0],choose_action(guard,x,g,ACTIONS)[0])
    def test_cal_selects_direct_under_nonrotational_stress(self):
        b,w=fixture(41,regime='affine');s,f,c,q,rr,ai,gg=w[0];p=acquire_utility(b,s,f,c,'cal_selected').proof
        self.assertIsNotNone(p);self.assertEqual(p.selected_kind,'direct_context');self.assertEqual(choose_utility_current(b,p,q[0]).status,'numeric_choice_only')
        b,w=fixture(41);s,f,c,q,rr,ai,gg=w[0];p=acquire_utility(b,s,f,c,'cal_selected').proof
        self.assertIsNotNone(p);self.assertEqual(p.selected_kind,'rotor');self.assertEqual(choose_utility_current(b,p,q[0]).status,'numeric_choice_only')
    def test_numeric_tie_and_shared_catalog_revision(self):
        b,w=fixture();p=[acquire_utility(b,*v[:3]).proof for v in w];self.assertTrue(all(v is not None for v in p));s,f,c,q,rr,ai,gg=w[0]
        for j in(0,1):b.write(obs('region0','r0-query0','r0-state0',STATE,np.array([.05,-.05,0.,0.]),f'r0-held0:{j}',f'r0-query0:{j}',revision=1),expected_prior=0)
        t=choose_utility_current(b,p[0],q[0]);self.assertEqual(t.status,'numeric_tie_refused');self.assertIsNone(t.candidate_action);self.assertEqual(len(t.utility_predictions),8)
        b.write(obs('catalog','catalog0','action0',CATALOG,.2*ACTIONS[0],'catalog-group0:0','catalog0:0',revision=1),expected_prior=0)
        self.assertTrue(all(choose_utility_current(b,p[i],w[i][3][0]).status=='stale_local_support'for i in(0,1)))
