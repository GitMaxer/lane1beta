"""Known qualified Wave24 source fixture stress: two actual feature laws,
not an independent accuracy sample or held outcome model selection."""
from pathlib import Path
from dataclasses import replace
import json
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_fast_tape_jan01.law import rebind
from ..purple_shared_law_jan01.benchmark import Arm,prefix_ops
from ..purple_shared_law_jan01.adversary import full_fit
from ..purple_shared_law_jan01.exchange import issue as baseline
from .cache import MetadataCache
from .exchange import issue,verify
def run(seed=25019):
 w=World(seed);fit=224;cal=80;samples=w.held[:4];o=KnowledgeBody('cache-known-dual-'+str(seed),[i for s in w.fit[:fit+1]+w.cal[:cal]+samples for i in s.ids],SCHEMA,deep_limit=2048)
 w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal');a=Arm('shared_integer',o.dumps(),seed);del o;fr=a.fit(seed,(8,17));assert set(a.laws)=={8,17},fr
 c=MetadataCache(a.a,512<<10);c.transact(tuple(op for s in samples for op in prefix_ops(s)));qs={f:tuple((request(s),f)for s in samples)for f in (8,17)}
 def read(f):
  raw=issue(c,a.laws[f],qs[f]);assert raw==baseline(a.a,a.laws[f],qs[f])and verify(raw,c,a.laws[f],qs[f]);return json.loads(raw)
 before={f:read(f)for f in (8,17)};assert set(c.scopes)=={8,17};p17=c.scopes[17].pin;scope17=c.scopes[17];old={f:a.laws[f]for f in (8,17)};roots={f:a.obs.tape.roots_for(f)for f in (8,17)};mem_before=c.accounting()
 z=w.fit[fit];z=replace(z,states=tuple({8:p[8]}for p in z.states));assert c.transact(full_fit(z)).status=='source_and_memory_current';assert not old[8].current()and old[17].current()and set(c.scopes)=={17}and c.scopes[17]is scope17 and c.scopes[17].pin==p17 and roots[17]==a.obs.tape.roots_for(17)and roots[8]!=a.obs.tape.roots_for(8)
 after={f:read(f)for f in (8,17)};assert all(r['result']['status']=='stale_or_unqualified_law'for r in after[8]['results']);assert all(r['result']['weights']==p['result']['weights']for r,p in zip(after[17]['results'],before[17]['results'],strict=True));
 try:rebind(old[8]);raise AssertionError('changed scope silently rebound')
 except ValueError:pass
 # Corrupt unaffected cached scope and ensure rebuilt actual proof.
 c.scopes[17]=replace(c.scopes[17],entities=frozenset());r=read(17);assert r==after[17]and c.scopes[17].seal==c.scopes[17].checksum()
 return dict(seed=seed,status='complete',scope='known qualified Wave24 fixture stress; NOT new independent accuracy panel',fit=fr,before_roots={str(f):(r[0].hex(),r[1].hex(),r[2])for f,r in roots.items()},after_roots={str(f):(r[0].hex(),r[1].hex(),r[2])for f in (8,17)for r in [a.obs.tape.roots_for(f)]},before=before,after=after,cache_before=mem_before,cache_after=c.accounting(),unaffected_scope_same_object=True,changed_scope_retired=True)
if __name__=='__main__':
 x=run();Path(__file__).with_name('dual_feature.json').write_text(json.dumps(x,indent=2)+'\n');print(x['status'],flush=True)
