"""Local detached tests from archived actual source/tree/base; synthetic events
only test arithmetic custody, never actual native qualification."""
import os,json,unittest,copy
from pathlib import Path
from dataclasses import replace
from fractions import Fraction as F
import numpy as np
from .lock import reconstruct,nominal
from .typed import build_typed,append_typed
from experiments.knowledge_core_unification.yellow.y611.prior import verify_binding
from experiments.knowledge_core_unification.yellow.y562.epoch import validate
from experiments.knowledge_core_unification.yellow.y557.plan import propose,transition
from experiments.knowledge_core_unification.yellow.y485.online import pack,unpack,deliver,digest
from experiments.knowledge_core_unification.yellow.y590.frontier import stamp
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import SparseCodec
ROOT=Path(os.environ.get('Y621_ARCHIVE','zap_four_zone_raw/y611/28671.json'))
@unittest.skipUnless(ROOT.exists(),'local actual archive unavailable, not shipped as raw')
class ArchiveTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  p=json.loads(ROOT.read_text());q,m,tt,l,pp,st,cc,mp,tonic,row,prior=reconstruct(p);cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);b,pp,st,bnd=verify_binding(q,m,l,tt,safe,route,cur,row['panel'],row['nomination']);r,c,_=nominal(q,l,tt,pp,b['mapping'],b['codecs'],bnd,row,cur);n,s,cs,pr=build_typed(q,m,l,tt,pp,st,b['codecs'],b['mapping'],cur,safe,route,row['stock_probe'],c);cls.f=(q,m,tt,l,pp,st,b['codecs'],b['mapping'],row,cur,safe,route,c,n,s,cs,pr)
 def test_locked_map_and_original_authority(self):
  q,m,tt,l,pp,st,cc,mp,row,cur,safe,route,c,n,s,cs,pr=self.f;self.assertTrue(cs[1].verify(tt[1]));cc[1].verify(tt[1]);self.assertEqual(c['new_current_units'],940849);self.assertEqual(c['new_current_units'],c['old_current_units']);self.assertEqual(c['new_target']['sha'],'c52355bc2994aeac03b957942d5a36f4e10267aee3e7d9c44a65ee6221cf6886');self.assertNotEqual(cs[1].map_sha,cc[1].map_sha)
  with self.assertRaises((ValueError,AssertionError)):replace(cc[1],electrodes=cs[1].electrodes,gains=cs[1].gains,map_sha=cs[1].map_sha).verify(tt[1])
 def test_stale_stock(self):
  q,m,tt,l,pp,st,cc,mp,row,cur,safe,route,c,n,s,cs,pr=self.f
  for field in ('owner_sha','root_sha'):
   v=copy.deepcopy(cur);v[field]='0'*64
   with self.assertRaises(ValueError):build_typed(q,m,l,tt,pp,st,cc,mp,v,safe,route,row['stock_probe'],c)
 def test_tampered_explicit_map(self):
  q,m,tt,l,pp,st,cc,mp,row,cur,safe,route,c,n,s,cs,pr=self.f;v=copy.deepcopy(c);v['entries'][0]['new_electrode']=127;v.pop('sha');v=stamp(v)
  with self.assertRaises(ValueError):build_typed(q,m,l,tt,pp,st,cc,mp,cur,safe,route,row['stock_probe'],v)
 def synthetic(self):
  q,m,tt,l,pp,st,cc,mp,row,cur,safe,route,c,n,s,cs,pr=self.f;d=propose(n,s,safe,(1,),'correct');br=copy.deepcopy(row['stock_probe']['raw']['branch_rows'][1]);base=unpack(br['raw_input']);de=deliver(d['targets'][1],base,adjust=allocate,radius=16);self.assertEqual(de['status'],'exact');self.assertEqual(de['realized'],d['targets'][1]);br.update(typed_current_map_sha=c['sha'],typed_base_exact=True);f=copy.deepcopy(row['shadow']['raw']['receipt']['frame']);sp=unpack(f['spikes']).copy();src=unpack(f['source']).copy();sp[1,0,0]=1;src[0,0]=1;f.update(spikes=pack(sp),source=pack(src));rb=[None]*4;rb[1]=(unpack(de['realized'])[list(n.electrodes[1])].astype('f8')*np.asarray(n.gains[1])).tolist();dels=[None]*4;dels[1]=de;_,receipt=transition(n,s,d,dels,f,rb);branches=[None]*4;branches[1]=br;raw=dict(receipt=receipt,branch_rows=branches,synthetic_only=True);scope=dict(owner_sha=cur['owner_sha'],root_sha=cur['root_sha'],tick=l.next_tick,action_sha=d['sha']);return raw,scope
 def test_synthetic_numeric_custody_and_roundtrip(self):
  q,m,tt,l,pp,st,cc,mp,row,cur,safe,route,c,n,s,cs,pr=self.f;raw,sc=self.synthetic()
  for obj in [raw,json.loads(json.dumps(raw))]:
   # Plan replay expects tuple safe; canonical raw parser used by native audit.
   from experiments.knowledge_core_unification.yellow.y596.screen import archive_representation
   obj=archive_representation(obj);after,rec=append_typed(q,m,l,c,n,s,cs,pr,obj,sc);v0,seen0=validate(q,m,l);v,seen=validate(q,m,after);self.assertEqual(seen0.sum(),12);self.assertEqual(seen.sum(),16);self.assertEqual(v[seen0].tobytes(),v0[seen0].tobytes());self.assertEqual(F(*after.spent)-F(*l.spent),F(940849,2**22));self.assertFalse(rec['physical_authority'])
 def test_synthetic_receipt_tampering(self):
  q,m,tt,l,pp,st,cc,mp,row,cur,safe,route,c,n,s,cs,pr=self.f;raw,sc=self.synthetic()
  for key,val in [('typed_current_map_sha','0'*64),('typed_base_exact',False)]:
   v=copy.deepcopy(raw);v['branch_rows'][1][key]=val
   with self.assertRaises(ValueError):append_typed(q,m,l,c,n,s,cs,pr,v,sc)
  with self.assertRaises(ValueError):append_typed(q,m,l,c,n,s,cs,pr,row['actual'],sc)

@unittest.skipUnless(ROOT.exists(),'local actual archive unavailable, not shipped as raw')
class ArchiveReplayDry(unittest.TestCase):
 def test_original_prior_helper_replay_only(self):
  from types import SimpleNamespace
  from unittest.mock import patch
  from . import replay_current as rc
  from experiments.knowledge_core_unification.yellow.y604.archive import calibrate
  from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
  from experiments.knowledge_core_unification.yellow.y556.map import choose
  from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
  from experiments.knowledge_core_unification.yellow.y557.plan import build,start
  from experiments.knowledge_core_unification.yellow.y562.epoch import begin
  from experiments.knowledge_core_unification.yellow.y558.run import safety
  from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
  from experiments.knowledge_core_unification.hkb.superposition import Memory
  from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
  from experiments.knowledge_core_unification.yellow.y611.prior import ModelTape
  a=json.loads(ROOT.read_text());w=world(a['seed']+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=a['seed']);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',a['source'],'patient'));tt=tuple(tree(t) for t in a['trees']);g=choose(q.packet.h()>0,tuple(len(valid(t)) for t in tt),safety(a['initial_chemistry']),active_cap=2);cc,p=build(q,m,g,tt,budget_multiple=1.);mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);l=begin(q,m,a['shared_scope']['clock'][0],p.budget,p.scale);s=start(p,l.start_tick);tonic=0
  rl=json.loads((Path(__file__).resolve().parents[1]/'y597'/'cal_lock.json').read_text());_,rw,rb,ew,_=calibrate(Path(os.environ.get('Y621_CAL_ARCHIVE',str(ROOT.parent.parent/'y591'))),rl);tape=ModelTape(rw,rb,ew,a['initial_clock'][0]);h0=q.validate(m).payload
  for rr in ROOT.with_suffix('.history.jsonl').read_text().splitlines():
   rh=json.loads(rr);pre=tape.prepare_history(rh['pre']);self.assertTrue(eq(pre,rh['history_pre']));tape.commit_history(pre,rh['frame'])
  core=SimpleNamespace(moe_cortex=SimpleNamespace(columns=[SimpleNamespace(dendrite=t) for t in tt]),spiking_language_loop=None);cnt={k:0 for k in ('shadow','stock_probe','active_preview','committed')}
  for ar in a['arms']['event_marginal']['records'][:5]:
   cur=ar['current'];row=dict(tick=l.next_tick)
   def mockpreview(*args,**kw):
    phase=args[9];cnt[phase]+=1;return ar[phase]
   def mockactual(*args,**kw):
    cnt['committed']+=1;return None,ar['actual']
   # Archive-only structural replay, no native call or new tick.
   with patch.object(rc,'rollback_preview',mockpreview),patch.object(rc,'execute_current',mockactual),patch.object(rc,'scope_state',lambda *a:cur),patch.object(rc,'chemistry',lambda *a:cur['resource']),patch.object(rc,'require_quiescent_prediction_credit',lambda *a:None):
    data=rc.probe_original(core,q,m,h0,l,p,s,cc,mp,tt,a['trees'],None,cur,tape,tonic,ar,cnt,lambda *a:None,row);l,p,s,cc,mp,tonic=rc.commit_original(core,q,m,l,None,cur,tape,tonic,ar,cnt,lambda *a:None,row,data)
   self.assertTrue(eq(row['post_ledger'],ar['post_ledger']))
  self.assertEqual(l.next_tick,162);self.assertEqual(tonic,405);self.assertEqual(cnt['committed'],5)

if __name__=='__main__':unittest.main()
