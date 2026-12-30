import unittest,dataclasses
from pilot_scope import Registry,LiteralOccurrence
from prepared_fact_view import FactEvidenceWindow,OccurrenceWindow
from benchmark_prepared_fact_view import actual,synthetic,make_fact
class PreparedFact(unittest.TestCase):
 def test_real_panel_and_source_revokes(self):
    q,f,queries=actual();w=FactEvidenceWindow.build(f,q)
    self.assertTrue(all(w.qualify(*r)==f._qualify(q,*r)for r in queries))
    a,b,op=queries[0];q.revoke(a.occurrence_id)
    with self.assertRaises((ValueError,RuntimeError)):w.qualify(a,b,op)
    w=FactEvidenceWindow.build(f,q);self.assertEqual(w.qualify(a,b,op)[0],'NO_SOURCE')
    r=next(iter(f.sources._occ.values()));f.sources.revoke(r.occurrence_id)
    with self.assertRaises((ValueError,RuntimeError)):w.qualify(*queries[1])
    w=FactEvidenceWindow.build(f,q);self.assertTrue(all(w.qualify(*r)==f._qualify(q,*r)for r in queries))
    f.close()
    with self.assertRaises((ValueError,RuntimeError)):w.qualify(*queries[1])
 def test_exact_span_duplicate_conflict_and_revision(self):
    reg=Registry();a=LiteralOccurrence('s','doc',0,'x',b'Alpha',0,5,'giver','person','Alpha')
    reg.add(a);b=dataclasses.replace(a,occurrence_id='same');reg.add(b);w=OccurrenceWindow.build(reg)
    self.assertEqual(w.current(a),reg.current(a));self.assertTrue(w.current(dataclasses.replace(a)));self.assertFalse(w.current(dataclasses.replace(a),exact_identity=True))
    c=dataclasses.replace(a,occurrence_id='conflict',role='receiver');reg.add(c)
    with self.assertRaises((ValueError,RuntimeError)):w.current(a)
    w=OccurrenceWindow.build(reg);self.assertFalse(w.current(a));self.assertFalse(w.current(c));reg.revoke(c.occurrence_id)
    w=OccurrenceWindow.build(reg);self.assertTrue(w.current(a));self.assertTrue(w.current(b))
    new=dataclasses.replace(a,occurrence_id='next',revision=1);reg.add(new);w=OccurrenceWindow.build(reg);self.assertFalse(w.current(a));self.assertTrue(w.current(new))
 def test_synthetic_outcomes_and_fact_epoch(self):
    q,f,queries=synthetic(64,15801);w=FactEvidenceWindow.build(f,q)
    self.assertTrue(all(w.qualify(*r)==f._qualify(q,*r)for r in queries))
    make_fact(f.sources,f,65,0,'g00000','r00000','c00','positive','external')
    with self.assertRaises((ValueError,RuntimeError)):w.qualify(*queries[0])
    w=FactEvidenceWindow.build(f,q);self.assertTrue(all(w.qualify(*r)==f._qualify(q,*r)for r in queries))
