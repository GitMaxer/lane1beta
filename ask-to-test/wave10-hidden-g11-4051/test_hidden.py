"""Owner-free actual native seam and source-only witness tests (no Flat acquisition)."""
import unittest
from types import SimpleNamespace
import torch
import run_g11 as g11
import source_hidden as sh
import panel_hidden as ph
from source_panel import Source
from relation_gate import Gate,ReadoutBanks,digest
from test_gate import Core,begin,end
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

class HiddenSourceTests(unittest.TestCase):
    def pair(self):
        return [Source(f"s{i}",0,ph.prompt("Ethan","Rachel",role,0).encode(),"train","B",0)for i,role in enumerate(sh.ROLES)]
    def test_exact_observed_grammar_both_participants(self):
        S,rows,truth=ph.inventory()
        self.assertEqual(len(S),34);self.assertEqual(len(truth),32)
        a,b=self.pair()
        self.assertEqual(sh.source_key(a),("observed_badge_role","sender","Ethan"))
        self.assertEqual(sh.source_key(b),("observed_badge_role","recipient","Rachel"))
        for s in S:
            f=sh.parse(s.raw);self.assertEqual(len(f.participants),2)
            for role,ref,span,marker in f.participants:
                self.assertEqual(s.raw[span[0]:span[1]].decode(),ref)
                self.assertIn(role,sh.ROLES)
            self.assertEqual(s.raw[f.asked_span[0]:f.asked_span[1]].decode(),f.asked)
            self.assertTrue(all(x not in s.prompt.lower()for x in ph.BADGES))
        self.assertEqual(sh.source_key(a),sh.source_key(Source("new",0,ph.prompt("Ethan","Maya","sender",1).encode(),"heldout","B",1)))
        self.assertIsNone(sh.parse(b"Dawn file: Ethan or Rachel sent a parcel to Maya. Give the sender badge."))
        self.assertIsNone(sh.parse(ph.prompt("Ethan","Ethan","sender",0).encode()))
    def test_role_tangent_not_badge_and_common_sham(self):
        a,b=self.pair();q=torch.arange(1,65,dtype=torch.float32);q=q/q.norm()
        for mode in ("source_cue","common_cue_sham"):
            x=[g11.transport(q,sh.source_key(s),mode)for s in (a,b)]
            self.assertAlmostEqual(x[0][1]["angle"],.35,places=6)
            self.assertAlmostEqual(x[1][1]["angle"],.35,places=6)
            self.assertEqual(torch.equal(x[0][0],x[1][0]),mode=="common_cue_sham")
    def test_actual_native_keyed_rows_independent_hidden_labels(self):
        ss=self.pair();q=torch.arange(1,65,dtype=torch.float32);q=q/q.norm()
        for mode in g11.ARMS:
            rec=[]
            for labels in ((15317,43506),(43506,15317)):
                c=Core();ro=c.dendritic_plateau_readout
                gate=Gate(c,ss,"stock"if mode=="stock"else"keyed",lambda r:None,key_fn=sh.source_key,parse_fn=sh.literal,capacity=32)
                with gate.scope([s.source_id for s in ss]):
                    qq=[]
                    for s in ss:
                        begin(gate,s,True)
                        qq.append(torch.nn.functional.normalize(g11.transport(q,sh.source_key(s),mode)[0],dim=0))
                        end(gate,s)
                    rr=[]
                    for x,label in zip(qq,labels):
                        i=ReadoutBanks._imprint_ca3_pole(ro,x,[1,2],[label],1.)
                        ro.register_episode_trace(i,[label]);rr.append(i)
                rec.append((rr,ro.w_ca3_attractors.clone()))
                if mode!="stock":
                    actual=[Flat._language_apical_cue(c,{"trace_status":"unique","trace":[labels[j]],"pole_idx":i},0)for j,i in enumerate(rr)]
                    self.assertEqual(torch.equal(*actual),mode!="source_cue")
                    if mode=="source_cue":
                        self.assertLess(float(actual[0]@actual[1]),.985)
            self.assertEqual(rec[0][0],rec[1][0]);self.assertTrue(torch.equal(rec[0][1],rec[1][1]))
    def test_unknown_key_no_global_foreign_bank_or_apical(self):
        ss=self.pair();q=torch.ones(64)/8;c=Core();ro=c.dendritic_plateau_readout
        gate=Gate(c,ss,"keyed",lambda r:None,key_fn=sh.source_key,parse_fn=sh.literal)
        with gate.scope([ss[0].source_id]):
            begin(gate,ss[0],True);end(gate,ss[0])
            k=ReadoutBanks._imprint_ca3_pole(ro,q,[1,2],[15317],1.)
            ro.register_episode_trace(k,[15317])
        unknown=Source("fresh",0,ph.prompt("Oliver","Rachel","sender",0).encode(),"negative","N",0)
        self.assertFalse(any(sh.source_key(unknown)in row for row in gate.rows))
        before=digest(ro);p,info=g11.empty_cleanup(ro,q)
        self.assertFalse(info);self.assertEqual(ro.last_top_pole_idx,-1);self.assertEqual(before,digest(ro));self.assertTrue(torch.equal(q,p))
        calls=[];ap=SimpleNamespace(valid=lambda:None,active_token=True)
        ans,why=g11.witnessed_apical(ap,lambda q:calls.append(q),q)
        self.assertIsNone(ans);self.assertFalse(calls);self.assertEqual(why,"no_current_source_row_witness")
if __name__=="__main__":unittest.main()
