"""Detached actual-order preview journal custody regression (synthetic rows)."""
import json,tempfile,unittest
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y622.audit import audit_preview_journal
class Journal(unittest.TestCase):
 def test_order_and_count(self):
  self.doc=dict(seed=28703,arm_order=['double','single'],preview_ticks=5,arms={'single':dict(records=[dict(shadow={'id':4},attempts=[dict(stock_probe={'id':5})])]),'double':dict(records=[dict(shadow={'id':1},attempts=[dict(stock_probe={'id':2},active_preview={'id':3})])])});good=[dict(phase=k,receipt={'id':i}) for i,k in enumerate(('shadow','stock_probe','active_preview','shadow','stock_probe'),1)]
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'28703.json';q=p.with_suffix('.journal.jsonl')
   def run(rows):q.write_text(''.join(json.dumps(x)+'\n' for x in rows));return audit_preview_journal(p,self.doc)
   self.assertEqual(run(good)['preview_journal_exact'],5)
   for bad in (good[:-1],good+[good[-1]],good[::-1],[{**good[0],'receipt':{'id':9}},*good[1:]]):
    with self.assertRaises(AssertionError):run(bad)
if __name__=='__main__':unittest.main()
