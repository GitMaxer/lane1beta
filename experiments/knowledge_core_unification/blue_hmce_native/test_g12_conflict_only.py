"""Actual native ReadoutMath/ReadoutBanks controlled component tests; no Flat owner."""
import types,unittest,collections
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.parts.banks import ReadoutBanks
from g12_source_panel import inventory,key
from g12_conflict_only import ConflictGate,tensor,family

def basis(i):z=torch.zeros(64,dtype=torch.float32);z[i]=1;return z

def sdr(i):z=torch.zeros(2048,dtype=torch.float32);z[i]=1;return z

class Core:
    def __init__(self):
        self.chemistry=types.SimpleNamespace(tick=0)
        self.ro=types.SimpleNamespace(w_ca3_attractors=torch.empty((0,64)),w_ca3_sdr=torch.empty((0,2048)),w_ca3_salience=torch.empty(0),sdr_column_usage=torch.ones(2048),last_top_pole_idx=-1,last_top_pole_resonance=0.,last_top_pole_salience=1.,last_ca3_no_match=True,last_consolidated_boost_applied=False)
        self.dendritic_plateau_readout=self.ro
        self.ro._compute_cortical_sdr2048=lambda ids,normalize=True:sum((sdr(t%2048)for t in ids if t<100),torch.zeros(2048))
        self.ro.clean_up_stimulus_in_ca3_attractor=lambda v,*a,**kw:ReadoutMath.clean_up_stimulus_in_ca3_attractor(self.ro,v,*a,**kw)
        self.ro.register_episode_trace=lambda row,ids:'unique'
        self.last_selected_ca3_pole_indices=[];self.last_selected_ca3_pole_resonances=[]
    def record(self,v,res):Flat._record_pole_telemetry_from_vectors(self,[v],[res])

class Tests(unittest.TestCase):
    def setUp(self):
        self.ss=inventory('A')+inventory('B');self.a=inventory('A')[0];self.a=next(x for x in self.ss if x.source_id==self.a.source_id);self.b=next(x for x in self.ss if x.source_id==self.a.source_id.replace('g12-A-','g12-B-'))
        self.wrong=next(x for x in self.ss if x.phase=='B'and x.split=='train'and family(key(x))!=family(key(self.b)))
        self.c=Core();self.log=[];self.g=ConflictGate(self.c,self.ss,self.log.append,capacity=32,seed=3581);self.qa=basis(0);self.qb=.9*basis(0)+(.19**.5)*basis(1);self.qwrong=.88*self.qb+((1-.88**2)**.5)*basis(2)
        self.passive_write(self.a,self.qa,[11]);self.log.clear()
    def begin(self,s,ids,train):self.g.source_event(dict(stage='hmce_begin',source=s.source_id,raw_sha=s.digest,split=s.split,train=train,prompt_ids=ids))
    def select(self,s,v,res):self.c.record(v,res);self.g.source_event(dict(stage='hmce_selected',source=s.source_id,selected_query=tensor(v),indices=list(self.c.last_selected_ca3_pole_indices),resonances=list(self.c.last_selected_ca3_pole_resonances)))
    def passive_write(self,s,q,ids):
        with self.g.scope([s.source_id]):
            self.begin(s,ids,True);self.select(s,q,0.);i=ReadoutBanks._imprint_ca3_pole(self.c.ro,q,ids,[999],1.);self.c.ro.register_episode_trace(i,[999,50256]);return i
    def admit_b(self):
        self.g.configure('conflict_true')
        with self.g.scope([self.b.source_id]):
            self.begin(self.b,[22],True);self.g.admission.begin();p,info=self.c.ro.clean_up_stimulus_in_ca3_attractor(self.qb,q_sdr2048=sdr(11));self.assertEqual(self.c.ro.last_top_pole_idx,0)
            n=self.g.admission.decide(self.c,self.qb,p,info,(self.b.prompt,),0,self.b.prompt,(22,),self.b.prompt,False,{})
            self.assertIsNotNone(n);self.c.record(n,0.);self.g.admission.finish(self.b,(n,[n],None),self.c);self.select(self.b,n,0.)
            i=ReadoutBanks._imprint_ca3_pole(self.c.ro,torch.nn.functional.normalize(n,dim=0),[22],[999],1.);self.c.ro.register_episode_trace(i,[999,50256]);self.assertEqual(i,1)
        self.assertIn(family(key(self.b)),self.g.verified);return i
    def read(self,s,q,ids,sd):
        with self.g.scope():
            self.begin(s,ids,False);p,inf=self.c.ro.clean_up_stimulus_in_ca3_attractor(q,q_sdr2048=sd);idx=int(self.c.ro.last_top_pole_idx);self.select(s,p,float(inf[0][0])if inf else 0.);return idx,p
    def test_passive_A_no_dual_authority(self):
        self.assertEqual(self.g.rows,[{key(self.a)}]);self.assertFalse(self.g.verified);self.g.configure('conflict_true');i,_=self.read(self.b,self.qb,[22],sdr(11));self.assertEqual(i,0);self.assertEqual(self.log[-1]['reason'],'no_verified_live_dual_facet')
    def test_actual_raw_admission_establishes_dual(self):
        self.admit_b();self.assertEqual(self.g.rows,[{key(self.a)},{key(self.b)}]);self.assertTrue(torch.equal(self.c.ro.w_ca3_attractors[0],self.qa));self.assertLess(float(torch.dot(self.c.ro.w_ca3_attractors[0],self.c.ro.w_ca3_attractors[1])),.985);self.assertTrue(self.g._live_evidence(key(self.a)))
    def test_actual_foreign_B_conflict_local_native_read(self):
        self.admit_b();i,p=self.read(self.b,self.qb,[22],sdr(11));self.assertEqual(i,1);self.assertTrue(torch.equal(p,self.c.ro.w_ca3_attractors[1]));z=[x for x in self.log if x['stage']=='conflict_corrected'][-1];self.assertEqual(z['foreign_row'],0);self.assertEqual(z['chosen_row'],1);self.assertTrue(z['actual_native_local_lookup'])
    def test_actual_old_A_read_conflict(self):
        self.admit_b();i,p=self.read(self.a,self.qa,[11],sdr(22));self.assertEqual(i,0);self.assertTrue(torch.equal(p,self.qa));z=[x for x in self.log if x['stage']=='conflict_corrected'][-1];self.assertEqual(z['foreign_row'],1);self.assertEqual(z['chosen_row'],0)
    def test_actual_native_writer_corrected_source_no_append(self):
        self.admit_b();before=self.c.ro.w_ca3_attractors.clone()
        with self.g.scope([self.b.source_id]):
            self.begin(self.b,[22],True);p,inf=self.c.ro.clean_up_stimulus_in_ca3_attractor(self.qb,q_sdr2048=sdr(11));self.select(self.b,p,float(inf[0][0]));row=ReadoutBanks._imprint_ca3_pole(self.c.ro,torch.nn.functional.normalize(p,dim=0),[22],[999],1.);self.c.ro.register_episode_trace(row,[999,50256]);self.assertEqual(row,1)
        self.assertTrue(torch.equal(before,self.c.ro.w_ca3_attractors));z=[x for x in self.log if x['stage']=='conflict_writer'][-1];self.assertFalse(z['native_new']);self.assertEqual(z['actual_writer_row'],1)
    def test_actual_native_subset_merge_and_unrelated_row_bytes(self):
        self.admit_b();before=self.c.ro.w_ca3_attractors.clone();old_sdr=self.c.ro.w_ca3_sdr[0].clone();old_sal=self.c.ro.w_ca3_salience[0].clone()
        with self.g.scope([self.b.source_id]):
            self.begin(self.b,[22],True);self.select(self.b,before[1],.3)
            row=self.g._merge_local(self.b,key(self.b),key(self.b),[1],before[1],[22],[999],1.)
            self.c.ro.register_episode_trace(row,[999,50256]);self.assertEqual(row,1)
        self.assertTrue(torch.equal(before,self.c.ro.w_ca3_attractors));self.assertTrue(torch.equal(old_sdr,self.c.ro.w_ca3_sdr[0]));self.assertTrue(torch.equal(old_sal,self.c.ro.w_ca3_salience[0]))
    def test_native_subset_refuses_new_row_no_live_mutation(self):
        from relation_gate import digest
        self.admit_b();before=digest(self.c.ro)
        with self.assertRaises(RuntimeError):
            with self.g.scope([self.b.source_id]):
                self.begin(self.b,[22],True);self.select(self.b,basis(10),0.)
                self.g._merge_local(self.b,key(self.b),key(self.b),[1],basis(10),[22],[999],1.)
        self.assertEqual(digest(self.c.ro),before)
    def test_matched_sham_actual_native_wrong_local_row(self):
        self.admit_b();self.g.configure('stock');i=self.passive_write(self.wrong,self.qwrong,[33]);self.assertEqual(i,2);self.g.configure('conflict_sham');i,p=self.read(self.b,self.qb,[22],sdr(11));self.assertEqual(i,2);z=[x for x in self.log if x['stage']=='conflict_corrected'][-1];self.assertTrue(z['sham']);self.assertEqual(len(z['own_eligible']),len(z['chosen_eligible']));self.assertNotEqual(z['key'],z['route']);self.assertEqual(z['foreign_row'],0)
    def test_global_and_local_actual_lookup_replay_exact(self):
        import numpy as np
        from audit_g12_conflict_fork import Bank,as_f32
        from relation_gate import FIELDS
        self.admit_b();self.read(self.b,self.qb,[22],sdr(11));z=[q for q in self.log if q['stage']=='conflict_corrected'][-1];b=Bank();b.values=[getattr(self.c.ro,k).numpy().copy()for k in FIELDS];b.rows=[{repr(k)for k in v}for v in self.g.rows]
        gi,gp,gc=b.replay(list(range(len(b.rows))),z['local_native_inputs'],False);li,lp,lc=b.replay(z['chosen_eligible'],z['local_native_inputs'],True)
        self.assertEqual(gi,z['foreign_row']);self.assertEqual(gc[0]['score'],z['foreign_score']);self.assertTrue(np.array_equal(gp,as_f32(z['foreign_pole'])));self.assertEqual(li,z['chosen_row']);self.assertEqual(lc,z['local_candidates']);self.assertTrue(np.array_equal(lp,as_f32(z['actual_local_pole'])))
    def test_checkpoint_exact_same_owner_and_foreign_refusal(self):
        snap=self.g.freeze_fork('ownerA','WA',0);saved={k:getattr(self.c.ro,k).clone()for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage')};self.admit_b()
        with self.assertRaises(RuntimeError):self.g.restore_fork(snap,'ownerA','WA',0)
        for k,v in saved.items():setattr(self.c.ro,k,v)
        self.g.restore_fork(snap,'ownerA','WA',0);self.assertEqual(self.g.rows,[{key(self.a)}]);self.assertFalse(self.g.verified)
        old=self.c.dendritic_plateau_readout;self.c.dendritic_plateau_readout=types.SimpleNamespace()
        with self.assertRaises(RuntimeError):self.g.restore_fork(snap,'ownerA','WA',0)
        self.c.dendritic_plateau_readout=old
    def test_unknown_source_and_stale_physical_provenance(self):
        self.admit_b();unknown=next(s for s in self.ss if s.phase=='B'and 'unknown_ref' in s.source_id);i,_=self.read(unknown,self.qb,[22],sdr(11));self.assertEqual(i,0);self.assertEqual(self.log[-1]['reason'],'no_verified_live_dual_facet')
        self.c.ro.w_ca3_attractors[1]=basis(3);i,_=self.read(self.b,self.qb,[22],sdr(11));self.assertEqual(i,0);self.assertEqual(self.log[-1]['reason'],'no_verified_live_dual_facet')
if __name__=='__main__':unittest.main()
