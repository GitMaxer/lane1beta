import asyncio, unittest
from dataclasses import replace
import torch
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
from reader import ReadLease,FIELDS,_bank_digest
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from edge_index import Schema,Cue,EdgeIndex

def occurrences(tag,words=('Liam','Nora'),roles=('giver','receiver'),revision=0,source=None,wrapper=''):
 raw=(wrapper+' | '.join(words)).encode();out=[];start=len(wrapper.encode())
 for i,(word,role)in enumerate(zip(words,roles)):
  b=word.encode();pos=raw.index(b,start);start=pos+len(b)
  out.append(LiteralOccurrence('scene',source or tag,revision,f'{tag}-{i}',raw,pos,start,role,'person',word))
 return tuple(out)

class Tests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1);self.ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=19);self.r=Registry();self.scope=PilotScope(self.ro,self.r,capacity=8)
  self.functional=Schema('transfer',('giver','receiver'),0,('scene','time'),(0,),'functional')
  self.multi=Schema('meet',('giver','receiver'),0,('scene','time'),(0,),'multi')
  self.unknown=Schema('maybe',('giver','receiver'),0,('scene','time'),(0,),'unknown')
  self.repeat=Schema('group',('giver','receiver','receiver'),0,('scene','time'),(0,),'multi')
  self.index=EdgeIndex(self.ro,self.scope,(self.functional,self.multi,self.unknown,self.repeat),cap=64)
  self.sources={k:occurrences(k,words,wrapper=wrapper)for k,words,wrapper in [('base',('Liam','Nora'),''),('para',('Liam','Nora'),'Witness: '),('other',('Liam','Owen'),''),('different',('Liam','Owen'),'Other scene: '),('query',('Liam','Nora'),'Rephrased: '),('negative',('Liam','Nora'),'Denied: '),('unknown',('Liam','Ada'),'Unclear: '),('foreign',('Mia','Nora'),'')]}
  self.sources['repeat']=occurrences('repeat',('Liam','Nora','Nora'),('giver','receiver','receiver'))
  self.sources['reordered']=occurrences('reordered',('Liam','Owen','Nora'),('giver','receiver','receiver'))
  self.sources['repeat2']=occurrences('repeat2',('Liam','Nora','Owen'),('giver','receiver','receiver'))
  for rs in self.sources.values():
   for r in rs:self.r.add(r)
  q=torch.eye(64)[0];self.q=q;bank=capture_bank(self.ro);stage=self.scope.stage(self.ro,bank,(),self.sources['base'][0],q.numpy().copy(),[1,7],[],1.)
  self.assertTrue(self.scope.validate_stage(self.ro,bank,(),stage));self.rows=stage.rows
  for k in FIELDS:setattr(self.ro,k,getattr(stage.bank,k).clone())
  self.sdr=ReadoutMath.compute_cortical_sdr2048([1,7],normalize=False);self.pin=_bank_digest(self.ro)
 def tearDown(self):
  self.assertEqual(_bank_digest(self.ro),self.pin);self.index.close();self.scope.close()
 def cue(self,k,schema=None,context=('s1','t1'),trajectory=('step0','step1')):
  c=Cue(schema or self.functional,self.sources[k],context,trajectory);return self.index.declare(self.ro,c)
 def with_decision(self,c):
  l=ReadLease(self.ro,self.scope,self.rows);d=l.cleanup(self.ro,c.anchor.raw.decode(),c.anchor,self.q,self.sdr);return l,d
 def add(self,c,tag,status='positive'):
  l,d=self.with_decision(c)
  with l:return self.index.observe(self.ro,c,l,d,tag,status)
 def read(self,c):
  l,d=self.with_decision(c)
  with l:return self.index.read(self.ro,c,l,d)
 def test_same_row_fact_paraphrase_and_functional_conflict(self):
  a=self.cue('base');p=self.cue('para');q=self.cue('query');b=self.cue('other');c=self.cue('different',context=('s2','t1'))
  self.assertTrue(self.add(a,'a'));self.assertTrue(self.add(p,'p'));self.assertTrue(self.add(p,'p')) # duplicate exact no-op
  self.assertEqual(self.read(q).status,'OBSERVED');self.assertEqual(self.read(q).positive_sources,(('base',0),('para',0)))
  self.assertEqual(self.read(b).status,'UNKNOWN');self.assertTrue(self.add(c,'c'));self.assertEqual(self.read(q).status,'OBSERVED')
  self.assertTrue(self.add(b,'b'));v=self.read(q);self.assertEqual(v.status,'CONFLICT');self.assertEqual(v.conflict_sources,(('other',0),));self.assertEqual(v.row,0)
  self.r.revoke(self.sources['other'][1].occurrence_id);self.assertEqual(self.read(q).status,'OBSERVED');self.assertEqual(self.read(b).status,'NO_AUTHORITY')
  self.assertEqual(self.read(c).status,'OBSERVED');self.assertEqual(v.native_trace_status,'UNBOUND_FACT_TRACE');self.assertFalse(v.execution_permitted)
 def test_multi_and_unknown_cardinality_no_forced_conflict(self):
  for schema in(self.multi,self.unknown):
   a=self.cue('base',schema);b=self.cue('other',schema);self.assertTrue(self.add(a,schema.relation+'a'));self.assertTrue(self.add(b,schema.relation+'b'))
   self.assertEqual(self.read(a).status,'OBSERVED');self.assertEqual(self.read(b).status,'OBSERVED')
 def test_negative_unknown_and_annotation_conflict(self):
  a=self.cue('base');n=self.cue('negative');q=self.cue('query');u=self.cue('unknown');self.assertTrue(self.add(n,'denied','negative'));self.assertEqual(self.read(q).status,'REFUTED')
  self.assertTrue(self.add(a,'yes'));self.assertEqual(self.read(q).status,'CONFLICT');self.assertTrue(self.add(u,'unknown','unknown'));self.assertEqual(self.read(u).status,'UNKNOWN')
  alt=Cue(self.functional,self.sources['base'],('other','t1'),('step0','step1'));self.assertIsNone(self.index.declare(self.ro,alt));self.assertEqual(self.read(a).status,'NO_AUTHORITY');self.assertEqual(self.read(q).status,'REFUTED')
 def test_role_multiplicity_trajectory_order(self):
  a=self.cue('repeat',self.repeat);b=self.cue('repeat2',self.repeat);c=self.cue('reordered',self.repeat)
  self.assertTrue(self.add(a,'aa'));self.assertEqual(self.read(b).status,'UNKNOWN');self.assertTrue(self.add(b,'bb'));self.assertEqual(self.read(c).status,'UNKNOWN')
  self.assertNotEqual(b.fact,c.fact);self.assertEqual(a.fact[-1][1],a.fact[-1][2]);self.assertEqual(len(a.fact[-1]),3)
  r=self.sources['repeat'];with_reused=(r[0],r[1],replace(r[1],occurrence_id='forged'))
  with self.assertRaises(ValueError):Cue(self.repeat,with_reused,('s1','t1'),())
 def test_forged_unknown_stale_foreign(self):
  a=self.cue('base');p=self.cue('para');foreign=self.cue('foreign');self.assertEqual(self.read(foreign).status,'NO_AUTHORITY')
  l,d=self.with_decision(a)
  with l:
   self.assertTrue(d.authority);self.assertFalse(self.index.observe(self.ro,p,l,d,'wrong','positive'))
   self.assertEqual(self.index.read(self.ro,replace(a),l,d).status,'NO_AUTHORITY')
   self.assertEqual(self.index.read(self.ro,a,l,replace(d,receipt=replace(d.receipt))).status,'NO_AUTHORITY')
   self.assertTrue(self.index.observe(self.ro,a,l,d,'good','positive'))
   with self.assertRaises(ValueError):self.index.observe(self.ro,a,l,d,'good','negative')
   async def foreign_task():
    with self.assertRaises(ValueError):self.index.read(self.ro,a,l,d)
   asyncio.run(foreign_task())
  with self.assertRaises(ValueError):self.index.read(self.ro,a,l,d)
  self.r.revoke(self.sources['base'][1].occurrence_id);self.assertEqual(self.read(a).status,'NO_AUTHORITY')
 def test_actual_native_trace_conflict_not_falsely_resolved(self):
  # Two arbitrary synthetic native trace payloads (not role/answer targets)
  # are written only to the actual tiny native fixture, NEVER to EdgeIndex.
  self.assertEqual(self.ro.register_episode_trace(0,[1,7]),'unique')
  self.assertEqual(self.ro.register_episode_trace(0,[2,8]),'ambiguous')
  trace_pin=(self.ro.w_episode_trace.clone(),self.ro.w_episode_trace_len.clone())
  a=self.cue('base',self.multi);b=self.cue('other',self.multi)
  self.assertTrue(self.add(a,'a'));self.assertTrue(self.add(b,'b'))
  for c in (a,b):
   v=self.read(c);self.assertEqual(v.status,'OBSERVED');self.assertEqual(v.row,0);self.assertEqual(v.native_trace_status,'UNBOUND_FACT_TRACE');self.assertFalse(v.execution_permitted)
   l,d=self.with_decision(c)
   with l:self.assertEqual(l.apical_context(self.ro,d.vector,d.vector,d.receipt)['trace_status'],'ambiguous')
  self.assertTrue(torch.equal(self.ro.w_episode_trace,trace_pin[0]));self.assertTrue(torch.equal(self.ro.w_episode_trace_len,trace_pin[1]))
 def test_late_revision_retracts_old_evidence(self):
  a=self.cue('base');p=self.cue('para');q=self.cue('query')
  self.assertTrue(self.add(a,'base'));self.assertTrue(self.add(p,'para'));self.assertEqual(len(self.read(q).positive_sources),2)
  changed=occurrences('para-v1',('Liam','Owen'),revision=1,source='para',wrapper='Corrected: ')
  for r in changed:self.r.add(r)
  self.assertEqual(self.read(q).positive_sources,(('base',0),));self.assertEqual(self.read(p).status,'NO_AUTHORITY')
  new=self.index.declare(self.ro,Cue(self.functional,changed,('s1','t1'),('step0','step1')))
  self.assertEqual(self.read(new).status,'UNKNOWN');self.assertTrue(self.add(new,'corrected'))
  self.assertEqual(self.read(q).status,'CONFLICT');self.assertEqual(self.read(q).conflict_sources,(('para',1),))
 def test_scan_reference_and_cap(self):
  # Independent direct scan of explicit source declarations/evidence, not
  # use of index buckets; deterministic exhaustive statuses for exact fixtures.
  cues=[self.cue(k)for k in('base','para','other','query','negative','unknown')]
  source=[]
  for i,(c,s)in enumerate(zip(cues,('positive','positive','positive','unknown','negative','unknown'))):
   self.assertTrue(self.add(c,str(i),s));source.append((c,s))
  def key(c):
   parts=tuple((r.scope,r.role,r.source_class,r.identity)for r in c.participants)
   return (c.schema.relation,c.participants[c.schema.anchor_position].scope,c.context,c.trajectory,parts)
  def slot(c):
   parts=tuple((r.scope,r.role,r.source_class,r.identity)for i,r in enumerate(c.participants)if i in c.schema.fixed_positions)
   return (c.schema.relation,c.participants[c.schema.anchor_position].scope,c.context,c.trajectory,parts)
  def scan(c):
   current=[(x,s)for x,s in source if all(self.r.current(r)for r in x.participants)]
   if not all(self.r.current(r)for r in c.participants):return 'NO_AUTHORITY'
   p=any(key(x)==key(c) and s=='positive'for x,s in current);n=any(key(x)==key(c) and s=='negative'for x,s in current)
   rival=any(slot(x)==slot(c) and key(x)!=key(c) and s=='positive'for x,s in current)
   return 'CONFLICT'if p and(n or rival)else 'OBSERVED'if p else 'REFUTED'if n else 'UNKNOWN'
  for rev in (None,self.sources['other'][1],self.sources['negative'][1],self.sources['para'][1]):
   if rev:self.r.revoke(rev.occurrence_id)
   for c in cues:self.assertEqual(self.read(c).status,scan(c))
  small=EdgeIndex(self.ro,self.scope,(self.functional,),cap=1);small.declare(self.ro,cues[0])
  with self.assertRaises(ValueError):small.declare(self.ro,cues[-1])
  self.assertEqual(small.counts()['declarations'],1);small.close()
if __name__=='__main__':unittest.main()
