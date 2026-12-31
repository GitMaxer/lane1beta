import os,unittest
from pathlib import Path
import numpy as np
import torch
from bpe_input import BPECodec,BPEInputAuthority
from bpe_benchmark import source_core,install_fact,fixture_request
from compiler import grounding,dataset,observed
from address import AddressAuthority
from bank import ContextBank,FIELDS
from apical_readback import ReadbackLease
from test_context import owner,Q
from ziwago.organism.trainer_handoff import data_sha256

def receiver_for(bank,owner_id,seed=8221):
    ro=owner(seed);_,b,entries=bank.snapshot(owner_id)
    for k in FIELDS:setattr(ro,k,getattr(b,k).clone())
    for i in range(len(entries)):
        # Artificial component marker trace, not learned language, no trace
        # labels ever enter the source address or memory cleanup.
        ro.register_episode_trace(i,[1200+i,1300+i])
    return ro

class ReadbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec=BPECodec(Path(os.environ["ORANGE_BPE_ASSETS"]))
        cls.g=grounding();cls.train,_=dataset()

    def setUp(self):
        self.binder=BPEInputAuthority(self.codec,self.g,self.train);self.k=source_core(8221)
        self.a=AddressAuthority(self.k,input_binding=self.binder);self.o=owner(8221)
        self.b=ContextBank(self.o,self.a)
        self.reqs=[]
        for i,v in enumerate(("h1","h2")):
            label={"roles":{"giver":"h0","receiver":v},"context":"k0","requested_role":"giver"}
            install_fact(self.k,("h0",v,"k0"))
            obj=observed("a"+str(i),"g",0,0,"h0",v,"k0","giver")
            req=fixture_request(self.k,obj,label);st=self.b.prepare(self.o,req,Q);self.b.commit(self.o,st)
            self.reqs.append(req)
        self.ro=receiver_for(self.b,self.o);self.lease=ReadbackLease(self.b,self.o,self.ro)

    def test_exact_row_not_q_only_and_owner_untouched(self):
        p=data_sha256(self.ro.export_state_dict())
        self.assertEqual(self.ro.resolve_episode_pole(torch.from_numpy(Q.copy()))[0],0)
        x,y=[self.lease.read(r,Q)for r in self.reqs]
        self.assertEqual((x.row,x.trace,y.row,y.trace),(0,(1200,1300),1,(1201,1301)))
        self.assertFalse(y.execution_permitted)
        self.assertEqual(p,data_sha256(self.ro.export_state_dict()))

    def test_revoked_cue_refuses_trace_without_fallback(self):
        r=self.reqs[0];self.binder.revoke_cue(r.scope,r.query_id,r.spans[0].cue.witnesses[0][0])
        x=self.lease.read(r,Q);self.assertEqual(x.status,"chart_revoked_cue");self.assertFalse(x.trace)
        self.assertEqual(self.lease.read(self.reqs[1],Q).row,1)

    def test_changed_receiver_threshold_trace_and_bank_refused(self):
        old=self.ro.apical_min_resonance;self.ro.apical_min_resonance=old+.01
        with self.assertRaises(ValueError):self.lease.read(self.reqs[0],Q)
        self.ro.apical_min_resonance=old;self.ro.register_episode_trace(0,[7,8])
        with self.assertRaises(ValueError):self.lease.read(self.reqs[0],Q)
        lease=ReadbackLease(self.b,self.o,self.ro);x=lease.read(self.reqs[0],Q)
        self.assertEqual(x.status,"trace_ambiguous");self.assertFalse(x.trace)
        self.assertEqual(lease.read(self.reqs[1],Q).trace,(1201,1301))
        self.ro.w_ca3_salience[0]+=1
        with self.assertRaises(ValueError):lease.read(self.reqs[1],Q)

    def test_generation_change_invalidates(self):
        self.b.commit(self.o,self.b.prepare(self.o,self.reqs[0],Q))
        with self.assertRaises(ValueError):self.lease.read(self.reqs[0],Q)

if __name__=="__main__":
    torch.set_num_threads(1);unittest.main()
