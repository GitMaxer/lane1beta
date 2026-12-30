import unittest,collections
from types import SimpleNamespace
import torch
import run_g11 as g11
import source_hidden as sh
import panel_v22 as ph
from source_panel import Source
from relation_gate import Gate,ReadoutBanks,digest
from test_gate import Core,begin,end
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
class MirrorRoleFactsTests(unittest.TestCase):
    def pair(self):
        # Same observed identity, different supplied grammatical roles.
        return [Source("sender",0,ph.prompt("Aaron","Sarah","sender",0).encode(),"train","B",0),
                Source("recipient",0,ph.prompt("Sarah","Aaron","recipient",0).encode(),"train","B",0)]
    def test_exact_mirror_sources_and_balanced_role_truth(self):
        S,a=ph.inventory("M0");T,b=ph.inventory("M1");self.assertEqual(S,T)
        self.assertEqual(len(S),34)
        for x,y in zip(a,b):
            self.assertEqual(x["prompt"],y["prompt"])
            if x["response"]is not None:self.assertNotEqual(x["response"],y["response"])
        for st in ph.STAGES:
            for rows in (a,b):
                self.assertEqual(collections.Counter(r["response"]for r in rows if r["stratum"]==st),{l:2 for l in ph.LABELS})
            for name in ph.NAMES:
                d={(mapping,r["role"]):r["response"]for mapping,rows in (("M0",a),("M1",b))for r in rows if r["stratum"]==st and r["reference"]==name}
                self.assertNotEqual(d["M0","sender"],d["M0","recipient"])
                self.assertEqual(d["M0","sender"],d["M1","recipient"]);self.assertEqual(d["M0","recipient"],d["M1","sender"])
        for x in S:self.assertFalse(any(l in x.prompt.lower()for l in ph.LABELS))
    def test_same_identity_role_key_and_source_angle(self):
        a,b=self.pair();self.assertEqual(sh.source_key(a),("observed_badge_role","sender","Aaron"));self.assertEqual(sh.source_key(b),("observed_badge_role","recipient","Aaron"))
        q=torch.arange(1,65,dtype=torch.float32);q=q/q.norm()
        for mode in ("source_cue","common_cue_sham"):
            x=[g11.transport(q,sh.source_key(s),mode)for s in (a,b)]
            self.assertAlmostEqual(x[0][1]["angle"],.35,places=6);self.assertAlmostEqual(x[1][1]["angle"],.35,places=6)
            self.assertEqual(torch.equal(x[0][0],x[1][0]),mode=="common_cue_sham")
    def test_actual_native_source_row_geometry_invariant_to_mirror_labels(self):
        ss=self.pair();q=torch.arange(1,65,dtype=torch.float32);q=q/q.norm()
        for mode in ("source_cue","common_cue_sham"):
            rec=[]
            for mapping in ph.MAPS:
                labels=tuple(ph.LABEL_IDS[ph.LABELS.index(ph.teacher_label(0,role,mapping))]for role in sh.ROLES)
                c=Core();ro=c.dendritic_plateau_readout
                gate=Gate(c,ss,"keyed",lambda r:None,key_fn=sh.source_key,parse_fn=sh.literal,capacity=32)
                with gate.scope([s.source_id for s in ss]):
                    qq=[]
                    for s in ss:
                        begin(gate,s,True);qq.append(torch.nn.functional.normalize(g11.transport(q,sh.source_key(s),mode)[0],dim=0));end(gate,s)
                    rr=[]
                    for x,label in zip(qq,labels):
                        i=ReadoutBanks._imprint_ca3_pole(ro,x,[1,2],[label],1.)
                        ro.register_episode_trace(i,[label]);rr.append(i)
                rec.append((rr,ro.w_ca3_attractors.clone()))
                actual=[Flat._language_apical_cue(c,{"trace_status":"unique","trace":[labels[j]],"pole_idx":i},0)for j,i in enumerate(rr)]
                self.assertEqual(torch.equal(*actual),mode=="common_cue_sham")
            self.assertEqual(rec[0][0],rec[1][0]);self.assertTrue(torch.equal(rec[0][1],rec[1][1]))
    def test_unknown_ref_cannot_borrow_global_authority(self):
        ss=self.pair();q=torch.ones(64)/8;c=Core();ro=c.dendritic_plateau_readout
        gate=Gate(c,ss,"keyed",lambda r:None,key_fn=sh.source_key,parse_fn=sh.literal)
        with gate.scope([ss[0].source_id]):
            begin(gate,ss[0],True);end(gate,ss[0])
            k=ReadoutBanks._imprint_ca3_pole(ro,q,[1,2],[ph.LABEL_IDS[0]],1.);ro.register_episode_trace(k,[ph.LABEL_IDS[0]])
        unknown=Source("fresh",0,ph.prompt("Lucy","Sarah","sender",0).encode(),"negative","N",0)
        self.assertFalse(any(sh.source_key(unknown)in r for r in gate.rows))
        before=digest(ro);p,info=g11.empty_cleanup(ro,q);self.assertFalse(info);self.assertEqual(ro.last_top_pole_idx,-1);self.assertEqual(before,digest(ro));self.assertTrue(torch.equal(q,p))
        calls=[];ap=SimpleNamespace(valid=lambda:None,active_token=True)
        ans,why=g11.witnessed_apical(ap,lambda q:calls.append(q),q)
        self.assertIsNone(ans);self.assertFalse(calls);self.assertEqual(why,"no_current_source_row_witness")
if __name__=="__main__":unittest.main()
