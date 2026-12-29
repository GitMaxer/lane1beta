"""RFC15: compositional lineage, bounded compute, causal feedback and restore."""
import json
import unittest
from unittest.mock import patch
import numpy as np
from semantic_atlas import AnchorStore, RoleBinding, PairSchema, _json
from morphogenesis import Morphogenesis, Wiring
from semantic_genome import (SemanticGenome,Gene,Chart,ContextIndex,components,split_wiring,chart_features,
                             restore,digest,cue_cell,PROBE_ROWS,BLOCK,MAX_RESIDENTS)
from genome_audit import Generator


def fixture():
    """Four hand-built charts for deterministic control tests only."""
    s=PairSchema(("a","b","c"),.01);bank={};charts=[];imports=[]
    for i,weight in enumerate((-1.,-2.,-3.,3.)):
        gene=Gene(s,"pin",((0,),),np.zeros(1),np.ones(1),np.array([[weight]]))
        bank[gene.id]=gene
        c=Chart(s,"pin",(gene.id,),np.ones(1),np.zeros(1),1e-5,1.,(),"import")
        charts.append(c);source=digest(["test source",i])
        imports.append(dict(chart=c.id,source=source,source_parent=None if i==0 else imports[-1]["source"],
                            source_receipt=None if i==0 else digest(["test receipt",i])))
    return SemanticGenome(s,"pin",bank,charts,imports)


def world(schema,w,n=20,target=2.13):
    s=AnchorStore(w,{"a":[1,0,0],"b":[1,1,0],"c":[0,0,1]})
    bindings=tuple(RoleBinding(f"{w}:{j}",w,schema.roles,("a","b","c")) for j in range(n))
    return s,bindings,{b.event:(target,) for b in bindings}


class GenomeTests(unittest.TestCase):
    def test_components_and_source_algebra(self):
        s=PairSchema(tuple("abcdef"),.01)
        # Disjoint edges (a,b) and (d,e), additional (a,c).
        ix={p:i for i,p in enumerate(s.pairs)};f=tuple((i,) for i in sorted([ix[0,1],ix[0,2],ix[3,4]]))
        w=Wiring(s,"pin",f,np.array([.1,.2,.3]),np.array([.5,.4,.3]),np.array([.4,-.1]),
                 np.arange(6).reshape(3,2)*.1,.01,1.)
        self.assertEqual(len(components(s,f)),2)
        genes=split_wiring(w);m=SemanticGenome.from_morphogenesis(Morphogenesis(w))
        # Same contribution with a different context bias is the same gene.
        from dataclasses import replace
        self.assertEqual(tuple(g.id for g in genes),tuple(g.id for g in split_wiring(replace(w,target=w.target+1))))
        chart=m.charts[0];self.assertEqual(len(m.genes),2)
        x=np.random.default_rng(42).normal(size=(9,3));pos={f:i for i,f in enumerate(f)}
        pred=chart.predict({g.id:g.contribute(x[:,[pos[k] for k in g.features]]) for g in genes})
        np.testing.assert_allclose(pred,w.predict_design(x),atol=2e-15)
        with self.assertRaises(ValueError):genes[0].weights[0,0]=4

    def test_context_prior_support_and_decay(self):
        r=ContextIndex();cell=cue_cell((.4,-.4));a,b=digest("a"),digest("b")
        self.assertEqual(r.rank(cell,(a,b)),())
        for _ in range(3):r.observe(cell,{a:True,b:False})
        self.assertEqual(r.rank(cell,(a,b)),(a,))
        r.observe(cell,{a:False});r.observe(cell,{a:False})
        self.assertEqual(r.rank(cell,(a,b)),())
        for _ in range(1000):r.observe(cell,{b:True})
        self.assertEqual(r.rank(cell,(a,b)),(b,))
        self.assertLessEqual(sum(r.cells[cell][b]),64)
        self.assertEqual(r.rank(None,(a,b)),())
        with self.assertRaises(ValueError):cue_cell((2,0))

    def test_ticket_replay_and_prior_probe(self):
        m=fixture();s,b,y=world(m.schema,"w1")
        t=m.issue(s,b,(0.,0.));self.assertEqual(len(t.residents),MAX_RESIDENTS)
        self.assertEqual(t.probe_cols,());self.assertEqual(t.pair_products,len(b))
        with self.assertRaises(ValueError):m.checkpoint()
        with self.assertRaises(ValueError):m.observe(t,{})
        with self.assertRaises(ValueError):m.issue(s,b)
        m.observe(t,y)
        with self.assertRaises(ValueError):m.observe(t,y)
        with self.assertRaises(ValueError):m.issue(s,b)
        s,b,y=world(m.schema,"w2",PROBE_ROWS+5)
        t=m.issue(s,b);self.assertEqual(len(t.probe_ids),4);self.assertEqual(len(t.probe_codes),PROBE_ROWS)
        self.assertEqual(t.probe_codes.dtype,np.int16);self.assertEqual(t.pair_products,len(b))
        with self.assertRaises(ValueError):t.probe_codes[0,0]=5
        rec=m.observe(t,y);self.assertEqual(rec["recall"],m.charts[-1].id)
        self.assertEqual(m.active,m.charts[-1].id)
        s,b,y=world(m.schema,"w3");t=m.issue(s,b)
        self.assertEqual(t.issued,m.charts[-1].id);self.assertEqual(t.probe_cols,())
        self.assertLess(m.observe(t,y)["issued_loss"],1e-20)

    def test_prefix_cannot_override_full_resident_failure(self):
        m=fixture();s,b,y=world(m.schema,"first",target=20.)
        m.observe(m.issue(s,b),y)
        s,b,y=world(m.schema,"second",n=PROBE_ROWS+20,target=20.)
        for e in b[:PROBE_ROWS]:y[e.event]=(-.71,)
        r=m.observe(m.issue(s,b),y)
        self.assertIsNone(r["recall"]);self.assertEqual(len(m.buffer),1)
        self.assertTrue(m.suspended)

    def test_recall_at_archive_capacity(self):
        m=fixture()
        with patch("semantic_genome.MAX_CHARTS",4):
            s,b,y=world(m.schema,"one");m.observe(m.issue(s,b),y)
            s,b,y=world(m.schema,"two");rec=m.observe(m.issue(s,b),y)
            self.assertEqual(rec["recall"],m.charts[-1].id)
            self.assertEqual(len(m.charts),4);self.assertFalse(m.buffer)
            blob,h=m.checkpoint();self.assertEqual(restore(blob,expected_digest=h,role_snapshot="pin").checkpoint(),(blob,h))

    def test_pending_checkpoint_and_bad_replay(self):
        m=fixture()
        for i in range(3):
            s,b,y=world(m.schema,f"f{i}",target=20.)
            m.observe(m.issue(s,b,(.2,.2)),y)
        self.assertGreater(len(m.buffer),0)
        blob,h=m.checkpoint();r=restore(blob,expected_digest=h,role_snapshot="pin")
        self.assertEqual(r.checkpoint(),(blob,h))
        with self.assertRaises(ValueError):restore(blob,expected_digest=h,role_snapshot="wrong")
        with self.assertRaises(ValueError):r.issue(s,b)
        p=json.loads(blob);p["payload"]["buffer"][0]["codes"][0][0]=5555;p["sha256"]=digest(p["payload"])
        with self.assertRaises(ValueError):restore(_json(p),expected_digest=p["sha256"],role_snapshot="pin")

    def test_context_switch_before_future_and_resident_bound(self):
        m=fixture();key=m.charts[-1].id;cell=cue_cell((.4,.4))
        for _ in range(3):m.context.observe(cell,{key:True})
        s,b,y=world(m.schema,"world")
        t=m.issue(s,b,(.4,.4))
        self.assertEqual(t.issued,key);self.assertTrue(t.routed);self.assertEqual(len(t.residents),2)
        self.assertEqual(m.context.cells[cell][key],(3,0))
        m.observe(t,y);self.assertEqual(m.context.cells[cell][key],(4,0))

    def test_real_learned_recombination_and_receipt(self):
        g=Generator(1417);source=g.warm();m=SemanticGenome.from_morphogenesis(source)
        before={k:v.payload() for k,v in m.genes.items()};initial=tuple(c.id for c in m.charts)
        for _ in range(BLOCK+2):
            s,b,y,cue,_=g.world("D",cue=False);m.observe(m.issue(s,b,cue),y)
        self.assertEqual(len(m.charts),4);self.assertEqual(len(m.genes),len(before))
        self.assertEqual({k:v.payload() for k,v in m.genes.items()},before)
        c=m.charts[-1];self.assertEqual(c.kind,"recombine");self.assertEqual(len(c.parents),2)
        self.assertTrue(set(c.parents)<=set(initial));self.assertEqual(chart_features(c,m.genes),g.truth("D"))
        receipt=json.loads(m.receipts[-1]);self.assertEqual(receipt["new_genes"],[])
        self.assertEqual(receipt["fit_coefficients"],4)
        blob,h=m.checkpoint();self.assertEqual(restore(blob,expected_digest=h,role_snapshot=g.pin).checkpoint(),(blob,h))
        p=json.loads(blob);r=p["payload"]["receipts"][0]
        r["cal_worlds"][0]=r["fit_worlds"][0];p["sha256"]=digest(p["payload"])
        with self.assertRaises(ValueError):restore(_json(p),expected_digest=p["sha256"],role_snapshot=g.pin)

    def test_genetic_content_address_integrity(self):
        m=fixture();blob,h=m.checkpoint();p=json.loads(blob)
        p["payload"]["genes"][0][1]["weights"][0][0]+=1.;p["sha256"]=digest(p["payload"])
        with self.assertRaises(ValueError):restore(_json(p),expected_digest=p["sha256"],role_snapshot="pin")


if __name__=="__main__":unittest.main()
