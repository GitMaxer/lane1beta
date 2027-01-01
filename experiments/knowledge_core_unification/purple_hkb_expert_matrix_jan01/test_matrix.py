import unittest,json
import numpy as np
from matrix import MatrixDirectory,scalar_rank,vector_rank,decision,ERR
from compact import QueryDirectory
from scaled_world import create
from bench17 import lock
from world import packet,EMPTY
from factor import sha,Policy,vector
from experiments.knowledge_core_unification.hkb.contract import decode,encode,LABELS
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.body import _receipt
class Tests(unittest.TestCase):
 def make(self,seed):
  w=create(seed,'held');b=w['interface'];reg=w['registry'];d=MatrixDirectory(b,reg,reg[0],7,('content','content2'));r=next(r for r in w['rows'] if r['factor']=='context' and r['kind']=='clean');return w,d,r,lock()['locked'],{'context':True,'role':True}
 def compare(self,w,d,r,p,v):
  reg=w['registry'];old=QueryDirectory(w['interface'],reg,reg[0],7,('content','content2'));a=old.query(r,p,v);z,diag=d.query(r,p,v,'partition');self.assertEqual(sha(a),sha(z));return z,diag
 def test_actual_near_duplicate_and_conflict(self):
  w,d,r,p,val=self.make(69901);reg=w['registry'];b=w['interface'];orig=w['banks']['context'][r['label']][0];ident=f'{reg[0]}-input-1100';ops=tuple(Write(packet(reg[0]+'-near',f'{reg[0]}-near-{g}',ident,'context-descriptor','descriptor-value',EMPTY,orig,reg),None) for g in (0,1));d.update(ops);z,diag=self.compare(w,d,r,p,val);self.assertIsNone(z['winner']);self.assertTrue(any(x['reason']=='rank_boundary' for x in diag));pins=tuple(_receipt(p) for p,o in b.owner._active.values() if o.event.endswith('-near'));self.assertEqual(len(pins),2)
  # Small legitimate perturbation in the first component pair of every field facet.
  updates=[]
  for pin in pins:
   obj=next(decode(raw) for op,raw in reversed(b.owner._journal) if op=='write' and decode(raw)['source']==pin[0]);obj['revision']=1;rows={}
   for i,l,weights in orig.rows:
    q=np.asarray(weights).copy();hi=int(np.argmax(q));lo=int(np.argmin(q));delta=min(1e-12,q[hi]/2);q[hi]-=delta;q[lo]+=delta;rows[LABELS[i]]=list(map(float,q))
   obj['after']=rows;updates.append(Write(encode(obj),0))
  d.update(tuple(updates));block=d.blocks['context'];self.assertNotEqual(block.proofs[block.ids.index(ident)][3],block.proofs[block.ids.index(r['label'])][3]);z,diag=self.compare(w,d,r,p,val);self.assertIsNone(z['winner']);self.assertTrue(any(x['reason']=='rank_boundary' for x in diag))
  # Full original required descriptor revoke -> unbounded missing competitor.
  old=w['banks']['context'][r['label']][1];d.update(tuple(Revoke(p) for p in old));z,diag=self.compare(w,d,r,p,val);self.assertEqual(z['status'],'unbounded_descriptor_competitor');self.assertIsNone(z['winner'])
 def test_actual_atomic_roster_aba(self):
  w,d,r,p,val=self.make(69903);reg=w['registry'];b=w['interface'];orig=w['banks']['context'][r['label']][0];ident=f'{reg[0]}-input-1100';ops=tuple(Write(packet(reg[0]+'-aba',f'{reg[0]}-aba-{g}',ident,'context-descriptor','descriptor-value',EMPTY,orig,reg),None) for g in (0,1));replica=create(w['seed'],'held');replica['interface'].write(ops);pins=tuple(_receipt(p) for p,o in replica['interface'].owner._active.values() if o.event.endswith('-aba'));self.assertEqual(len(pins),2);before=b._state();old=d.query(r,p,val)[0];d.update(ops+tuple(Revoke(p) for p in pins));self.assertEqual(before[1:],b._state()[1:]);self.assertEqual(b._state()[0]-before[0],4);new,diag=self.compare(w,d,r,p,val);self.assertNotEqual(old['state'],new['state']);self.assertEqual(old['winner'],new['winner']);self.assertEqual(old['roster'],new['roster']);self.assertEqual(old['descriptor_proof'],new['descriptor_proof'])
 def test_boundary_actual_source(self):
  w,d,r,p,val=self.make(69907);b=d.blocks['context'];x,ks=b.arrays();mx,mk=vector(r['field']);spec=p['modes']['dual']['context'];base=Policy(**spec['policy']);count=0
  for weights in spec['weights']:
   wgt=np.asarray(weights);rank=scalar_rank(mx,mk,x,ks,b.ids,wgt,base);self.assertGreaterEqual(len(rank),2);a=rank[0][1];gap=rank[1][1]-a
   for cutoff in (np.nextafter(a,-np.inf),a,np.nextafter(a,np.inf)):
    for margin in (np.nextafter(gap,-np.inf),gap,np.nextafter(gap,np.inf)):
     q=Policy(float(cutoff),float(margin),base.min_coverage);z,rr,reason=vector_rank(mx,mk,x,ks,b.ids,wgt,q,'partition');self.assertEqual(z,decision(rank,q));self.assertNotEqual(reason,'certified_vector');count+=1
  self.assertEqual(count,18)
 def test_actual_partial_descriptor(self):
  w,d,r,p,val=self.make(69911);b=w['interface'];orig,pins=w['banks']['context'][r['label']];keep=orig.rows[:2];ops=[]
  for pin in pins:
   obj=next(decode(raw) for op,raw in reversed(b.owner._journal) if op=='write' and decode(raw)['source']==pin[0]);obj['revision']=1;obj['after']={LABELS[i]:list(v) for i,l,v in keep};obj['after_levels']={LABELS[i]:l for i,l,v in keep};ops.append(Write(encode(obj),0))
  d.update(tuple(ops));z,diag=self.compare(w,d,r,p,val);self.assertEqual(z['status'],'unbounded_descriptor_competitor');self.assertIsNone(z['winner']);self.assertFalse(d.blocks['context'].qualified[d.blocks['context'].ids.index(r['label'])])
 def test_outside_roster_replacement(self):
  w,d,r,p,val=self.make(69909);d.blocks={}
  with self.assertRaises(ValueError):d.query(r,p,val)
if __name__=='__main__':unittest.main()
