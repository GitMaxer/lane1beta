import unittest,random
from bitmap_sbc import BitmapSBC,threshold
from tools.probes.deep_research.historical_exact_dht import HistoricalExactDHT,HistoricalRow
class BitmapTests(unittest.TestCase):
 def test_threshold(self):
  x=[0b11101,0b10111,0b00111,0b11111];g=threshold(x,4)
  for n in range(1,5):self.assertEqual(g[n],sum((1<<i)for i in range(5)if sum(p>>i&1 for p in x)>=n))
 def test_exact(self):
  for b in (8,9,16,19,32):
   for w in(2,7,64):
    r=random.Random(b*w); s=4
    def codes():return tuple(tuple(r.randrange(w)for _ in range(b))for _ in range(s))
    rows=tuple(HistoricalRow(i*3,codes(),r.choice([-0.5,0.,0.4,1.]))for i in range(53))
    h=HistoricalExactDHT(rows,source_receipt_sha256='0'*64,shards=s,blocks=b,block_len=w);idx=BitmapSBC(h)
    for q in [codes()for _ in range(9)]+[row.original_codes for row in rows[:8]]:
     for a in (True,False):self.assertEqual(h._score(q,17),idx.query(q,17,a)[0])
 def test_empty_inactive_ties(self):
  b=16;w=64;z=tuple((round(.5*(w-1))+3*i)%w for i in range(b));q=(z,z,z,z)
  for rows in ((),tuple(HistoricalRow(i*3,q,0.)for i in range(10))):
   h=HistoricalExactDHT(rows,source_receipt_sha256='1'*64,shards=4,blocks=b,block_len=w);x=BitmapSBC(h)
   self.assertEqual(h._score(q,5),x.query(q,5,False)[0]);self.assertEqual(x.candidates(q)[1],0)
   with self.assertRaises(ValueError):x.query(((0,),)*4)
if __name__=='__main__':unittest.main()

class NativeMetricTests(unittest.TestCase):
 def test_native_scalar(self):
  from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
  import heapq
  r=random.Random(9351);d=SBCVSAShardedHippocampus(shard_capacity=47)
  for i in range(55):d.store_composite_episode([tuple(r.randrange(64)for _ in range(16))for _ in range(4)],r.random())
  rows=tuple(HistoricalRow(e,d.episode_slot_codes[e],d.episodes_vsa[e][1])for e in sorted(d.episodes_vsa));h=HistoricalExactDHT(rows,source_receipt_sha256='2'*64,shards=4,blocks=16,block_len=64);ix=BitmapSBC(h)
  for q in (row.original_codes for row in rows[:13]):
   candidates=[]
   for row in rows:
    score=0.;hits=0
    for s,(a,b)in enumerate(zip(q,row.original_codes)):
     sim=d.block_similarity(a,b,sparse_activity=s==1)
     if sim>=.25:score+=sim*(1.+.05*row.salience);hits+=1
    if hits:candidates.append((row.episode_id,score,hits))
   self.assertEqual(tuple(heapq.nsmallest(13,candidates,key=lambda x:(-x[1],x[0]))),ix.query(q,13,False)[0])
