"""Prospective contract fixture only; no actual native owner/effect."""
import dataclasses,math,unittest,functools
import numpy as np
import torch
from test_native_read_v11 import Fixture,REPO,ASSETS
from source_phase_factorial_v17 import *
from phase_plasticity_v16 import error_directions

def owner(tag,tick=0,updates=0,W=None,enroll=None):
    return OwnerStamp(H([tag,'raw']),W or H([tag,'W']),tick,updates,H([tag,'rng']),H([tag,'chem']),H([tag,'ca3']),H([tag,'mesh']),H([tag,'lease']),enroll or H('same enrolment'),H('same runtime'),H('same assets'),H(tuple(range(VOCAB))))
@functools.lru_cache(maxsize=32)
def score(w):
    x=np.zeros(VOCAB,dtype='<f4');x[w]=1.;return x.tobytes()
@functools.lru_cache(maxsize=32)
def err(mode,target):
    e=-torch.softmax(torch.zeros(VOCAB,dtype=torch.float32),dim=0);e[target]+=1.
    raw=e.numpy().tobytes()
    if mode=='stock_error':return LocalError(raw,raw,())
    real,sham,d=error_directions(e,target,EOS,'ONSET','synthetic-fixture')
    return LocalError(raw,(real if mode=='phase_slack'else sham).numpy().tobytes(),()if mode=='phase_slack'else d['distractors'])
def read(panel,k,stamp,correct=True,eventless=False):
    target=panel.targets[k].tokens;ids=target if correct else(EOS,);prefix=();rows=[]
    for i,w in enumerate(ids):
        rows.append(Decision(i,prefix,not eventless,(stamp.tick+2*i+1,),None if eventless else w,None if eventless else score(w)))
        if eventless:break
        prefix+=(w,)
    return FreeRead(k,stamp,stamp,tuple(rows),False,True)
def writes(acq,mode,amounts=(.01,.01,.01)):
    panel=acq.plan.panel;last=acq.stamp.W;tick=acq.stamp.tick;up=acq.stamp.updates;out=[]
    for i,slot in enumerate(panel.slots):
        l=panel.lesson_map[slot[0]];target=l.teacher_ids[slot[1]];amount=amounts[l.wave-1];z=H([mode,i,last]);local=mode if slot[2]=='ONSET'else'stock_error'
        r=Write(slot[0],slot[1],slot[2],slot[3],True,tick,tick+5,(tick+3,tick+4,tick+5),last,z,up,up+1,amount,amount,H(['delta',i,mode]),z,H(['read',i]),sha(np.zeros(VOCAB,dtype='<f4').tobytes()),local,acq.guard_sha,0.,H(['fixture-writer',i,mode]),err(local,target),None,H(['fixture-physical',i,mode]),np.zeros(VOCAB,dtype='<f4').tobytes());out.append(r);last=z;tick+=5;up+=1
    return tuple(out)
def cue(panel,lesson,mode):
    a=np.zeros(64,dtype='<f4');a[0]=1.;b=np.zeros(64,dtype='<f4');b[0]=math.cos(ANGLE);i=2 if mode=='common_sham'else 3+int(lesson.source_sha[:2],16)%61;b[i]=math.sin(ANGLE)
    return Cue(lesson.digest,lesson.source_sha,mode,H(['fixture_occurrence',lesson.source_sha]),True,a.tobytes(),b.tobytes(),b.tobytes(),sha(b.tobytes()),sha(b.tobytes()),H(['fixture_source_direction',mode,panel.sources[lesson.source_sha].geometry_key if mode=='source_cue'else 'common']),None,None,False)
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=Fixture(REPO,ASSETS/'data/gpt2');cls.panel=build_panel(f.tokenize);cls.plan=Plan(cls.panel,3719);cls.stamp=owner('A',enroll=cls.panel.enrollment_sha);cls.guard=GuardBasis(cls.panel.groups['A_train'],tuple(H(['actual fixture old train read',k])for k in cls.panel.groups['A_train']),H('guard basis'),H('guard margin reserve'));cls.acq=Acquired(cls.plan,cls.stamp,tuple(read(cls.panel,k,cls.stamp)for k in cls.panel.A),cls.guard,fixture=True);cls.cal=Calibration(cls.acq,cls.stamp,cls.stamp,writes(cls.acq,'stock_error'),fixture=True)
    def complete(self,mode,amounts=(.0065,.0065,.0065),held_n=0,loseA=False,mismatch_first=False):
        a=Arm(self.acq,self.cal,mode,self.stamp,fixture=True);held=set(self.panel.Bheld[:held_n]);phase=mode.split('__')[1]
        for i,r in enumerate(writes(self.acq,phase,amounts)):
            if r.position==0:
                c=cue(self.panel,self.panel.lesson_map[r.lesson_sha],a.source_mode)
                if mismatch_first and i==0:
                    b=np.zeros(64,dtype='<f4');b[0]=math.cos(ANGLE);b[63]=math.sin(ANGLE);q=b.tobytes();c=dataclasses.replace(c,delivered=q,postcleanup=q,actual_precleanup_sha=sha(q),actual_postcleanup_sha=sha(q))
                a.cue(c)
            r=dataclasses.replace(r,source_cue_receipt=a.cues[r.lesson_sha].digest);a.write(r)
            if (i+1)%64==0:
                wave=(i+1)//64;st=owner([mode,wave],r.end_tick,r.update_after,r.w_after,self.stamp.enrollment)
                rr=tuple(read(self.panel,k,st,correct=(k in self.panel.A and not(loseA and k==self.panel.A[0]))or k in self.panel.Btrain or k in held)for k in self.panel.expected_panel(wave))
                a.checkpoint(wave,st,rr)
        a.close(self.stamp,tuple(UnknownRefusal(k,st,st,0,False,False,False)for k in self.panel.unknown));return a
    def test_inventory_hidden_and_independent_novelty(self):
        p=self.panel;self.assertEqual(len(p.sources),76);self.assertEqual(len(p.A),24);self.assertEqual(len(p.Bheld),32);self.assertEqual(len(p.lessons),96);self.assertEqual(len(p.slots),192)
        self.assertTrue(all(x not in p.expected_panel(1) and x not in p.expected_panel(2)for x in p.Bheld));self.assertEqual(set(p.unknown)&set(p.targets),set());self.assertTrue(all(k in p.expected_panel(3)for k in p.A))
        self.assertEqual(p.sources[p.Btrain[0]].split,'train');self.assertEqual(p.sources[p.Bheld[0]].split,'heldout')
        self.assertFalse(self.plan.status()['native_activation'])
        l=p.lessons[0];changed=dataclasses.replace(l,teacher_ids=(101,EOS));self.assertEqual(l.digest,changed.digest);self.assertNotEqual(l.teacher_stream_sha,changed.teacher_stream_sha)
        with self.assertRaises((ValueError,RuntimeError)):self.plan.actual_activation()
    def test_full_same_owner_fixture_factorial_and_temporal_paths(self):
        arms=[self.complete(m,amounts=(.008,.006,.0055)if i==3 else(.0065,.0065,.0065),held_n=n,loseA=i==0)for i,(m,n)in enumerate(zip(ARMS,(0,8,8,24)))];r=factorial(self.acq,self.cal,arms)
        self.assertTrue(r['matched_comparison']);self.assertEqual(r['interaction_counts']['B_held_exact'],8);self.assertFalse(r['native_activation']);self.assertFalse(r['release_permitted']);self.assertEqual(r['arms'][ARMS[3]]['A_old_exact'],24);self.assertNotEqual(r['arms'][ARMS[0]]['temporal_path'],r['arms'][ARMS[3]]['temporal_path']);self.assertEqual(r['arms'][ARMS[0]]['A_old_exact'],23);self.assertFalse(r['arms'][ARMS[3]]['joint_strict_A_all_checkpoints_B_all_held'])
    def test_unmatched_no_interaction(self):
        a=[self.complete(m,amounts=(.005,.005,.005)if i==3 else(.0065,.0065,.0065))for i,m in enumerate(ARMS)];r=factorial(self.acq,self.cal,a);self.assertFalse(r['matched_comparison']);self.assertIsNone(r['interaction_counts'])
    def test_wrong_A_owner_and_source_target_refuse(self):
        other=owner('separately-trained-A');
        with self.assertRaises((ValueError,RuntimeError)):Arm(self.acq,self.cal,ARMS[0],other,fixture=True)
        rr=tuple(read(self.panel,k,self.stamp)for k in self.panel.A)
        with self.assertRaises((ValueError,RuntimeError)):Acquired(self.plan,self.stamp,rr[:-1],self.guard,fixture=True)
        with self.assertRaises((ValueError,RuntimeError)):Acquired(self.plan,self.stamp,(read(self.panel,self.panel.A[0],self.stamp,False),*rr[1:]),self.guard,fixture=True)
        with self.assertRaises((ValueError,RuntimeError)):Calibration(self.acq,self.stamp,other,writes(self.acq,'stock_error'),fixture=True)
        bad=dataclasses.replace(self.guard,source_shas=(self.panel.groups['A_grammar'][0],*self.guard.source_shas[1:]))
        with self.assertRaises((ValueError,RuntimeError)):Acquired(self.plan,self.stamp,rr,bad,fixture=True)
        with self.assertRaises((ValueError,RuntimeError)):Arm(self.acq,self.cal,ARMS[0],self.stamp)
    def test_cue_order_no_duplicate_foreign_and_eventless_write(self):
        a=Arm(self.acq,self.cal,ARMS[3],self.stamp,fixture=True);r=writes(self.acq,a.phase_mode,(.0065,.0065,.0065))[0];l=self.panel.lesson_map[r.lesson_sha];c=cue(self.panel,l,a.source_mode)
        with self.assertRaises((ValueError,RuntimeError)):a.write(r)
        with self.assertRaises((ValueError,RuntimeError)):a.cue(dataclasses.replace(c,foreign_fallback=True))
        with self.assertRaises((ValueError,RuntimeError)):a.cue(dataclasses.replace(c,protected_delivery=False))
        a.cue(c);r=dataclasses.replace(r,source_cue_receipt=c.digest)
        with self.assertRaises((ValueError,RuntimeError)):a.cue(c)
        with self.assertRaises((ValueError,RuntimeError)):a.write(dataclasses.replace(r,eventful=False,update_after=r.update_before))
        with self.assertRaises((ValueError,RuntimeError)):a.write(dataclasses.replace(r,local_error=err('stock_error',l.teacher_ids[0])))
        with self.assertRaises((ValueError,RuntimeError)):a.write(dataclasses.replace(r,actual_scores=score(101)))
        a.write(r)
    def test_score_eventless_and_unknown_refuse(self):
        k=self.panel.A[0];rr=read(self.panel,k,self.stamp,eventless=True);z=rr.evaluate(self.panel.targets[k]);self.assertFalse(z['exact']);self.assertTrue(z['unavailable']);self.assertFalse(z['natural_eos'])
        d=dataclasses.replace(read(self.panel,k,self.stamp).decisions[0],winner=EOS)
        with self.assertRaises((ValueError,RuntimeError)):d.verify()
        with self.assertRaises((ValueError,RuntimeError)):UnknownRefusal(self.panel.unknown[0],self.stamp,self.stamp,1,True,False,False).verify()
    def test_first_same_owner_phase_partner_comparator_not_fabricated(self):
        a=[self.complete(m,mismatch_first=i==2)for i,m in enumerate(ARMS)]
        z=factorial(self.acq,self.cal,a);self.assertFalse(z['first_cue_same_base_and_phase_partner_exact']);self.assertFalse(z['matched_comparison']);self.assertIsNone(z['interaction_counts'])
        l=self.panel.lessons[0].digest
        with self.assertRaises(TypeError):a[2].cues[l]=a[1].cues[l]
        with self.assertRaises(AttributeError):self.acq.stamp=owner('foreign')
        a[2]._cues[l]=a[1].cues[l]
        with self.assertRaises((ValueError,RuntimeError)):factorial(self.acq,self.cal,a)
    def test_old_missing_checkpoint_no_held_leak(self):
        a=Arm(self.acq,self.cal,ARMS[0],self.stamp,fixture=True);rs=writes(self.acq,a.phase_mode,(.0065,.0065,.0065))
        for r in rs[:64]:
            if r.position==0:a.cue(cue(self.panel,self.panel.lesson_map[r.lesson_sha],a.source_mode))
            r=dataclasses.replace(r,source_cue_receipt=a.cues[r.lesson_sha].digest);a.write(r)
        z=rs[63];s=owner('checkpoint',z.end_tick,z.update_after,z.w_after,self.stamp.enrollment);rr=tuple(read(self.panel,k,s)for k in self.panel.expected_panel(1))
        with self.assertRaises((ValueError,RuntimeError)):a.checkpoint(1,s,rr[:-1])
        with self.assertRaises((ValueError,RuntimeError)):a.checkpoint(1,s,rr+(read(self.panel,self.panel.Bheld[0],s),))
        a.checkpoint(1,s,rr)
if __name__=='__main__':unittest.main()
