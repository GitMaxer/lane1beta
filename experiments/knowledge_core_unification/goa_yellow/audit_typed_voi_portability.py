"""Independent port-only class-identity regression; run in isolated processes.
No provider execution, HKB write, native or learned outcome evaluation.
"""
import os,sys,importlib,json,gzip,hashlib
from pathlib import Path
from dataclasses import asdict,replace
from unittest.mock import patch
ROOT=Path(os.environ['GOA_FROZEN_VOI_AUDIT_ARCHIVES'])
mode=os.environ['GOA_PORTABLE_IMPORT_MODE']
pkg='experiments.knowledge_core_unification.goa_yellow.'
prefix=pkg if mode in ('package','mixed') else ''
def imp(name):return importlib.import_module(prefix+name)
A=imp('typed_voi_advisory')
S=imp('frozen_voi_shadow')
P=imp('frozen_voi_zero_filter_shadow_portable')
G=imp('frozen_voi_zero_filter_shadow_guard_portable')
T=imp('test_typed_voi_advisory').Typed
assert A.ShadowSuggestion is P.ShadowSuggestion is S.ShadowSuggestion
assert A.suggest_filtered_guarded is G.suggest_filtered_guarded
assert G._suggest is P.suggest_filtered
policy=G.load_frozen_guarded(ROOT/'U16_FROZEN_SWITCH_POLICY.json')
if mode=='package':
    pkgpath=Path(A.__file__).parent.resolve()
    assert pkgpath not in [Path(p or '.').resolve() for p in sys.path]
    assert 'frozen_voi_shadow' not in sys.modules
historical=None
if mode in ('standalone','mixed'):
    historical=importlib.import_module('frozen_voi_zero_filter_shadow')
    if mode=='mixed':assert historical.ShadowSuggestion is not A.ShadowSuggestion
manifest={
 'U16_SWITCH_COHORT_RESULTS.json.gz':(('cohort','broad'),830),
 'U16_ZERO_FILTER_VOI_RESULTS.json.gz':(('rows',),768),
}
counts={}; digest=hashlib.sha256()
for name,(keys,denom) in manifest.items():
    raw=(ROOT/name).read_bytes()
    d=json.loads(gzip.decompress(raw))
    n=0
    for rows in (d[k] for k in keys):
        for r in rows:
            if not r['eligible']:continue
            f=tuple(a['features'] for a in r['actions'])
            for learn in (False,True):
                z=G.suggest_filtered_guarded(f,policy,learn=learn)
                assert type(z) is A.ShadowSuggestion
                if historical is not None:
                    assert asdict(z)==asdict(historical.suggest_filtered(f,policy,learn=learn))
                digest.update(json.dumps(asdict(z),sort_keys=True,separators=(',',':')).encode()+b'\n')
                n+=1
    assert n==denom*2
    counts[name]={'sha256':hashlib.sha256(raw).hexdigest(),'modes':n}
T.setUpClass(); t=T()
w,p,laws,pin,qs,req,keys=t.make(); i=t.issue(w,p,req,keys)
x=t.call(w,laws,pin,qs,i.authority)
assert x.status=='qualified_frozen_advisory'
f=tuple(asdict(v) for v in x.features)
z=G.suggest_filtered_guarded(f,policy,learn=True)
# Exact-class check must reject a different class with identical copied fields.
class Foreign(S.ShadowSuggestion):pass
bad=[Foreign(**asdict(z)),replace(z,execution_permitted=True),replace(z,suggested_index=999)]
if mode=='mixed':
    bad.append(historical.suggest_filtered(f,policy,learn=True))
elif mode=='standalone':
    # Other package class imported under mixed path remains distinct.
    cls=importlib.import_module(pkg+'frozen_voi_shadow').ShadowSuggestion
    assert cls is not S.ShadowSuggestion
    bad.append(cls(**asdict(z)))
for v in bad:
    with patch.object(A,'suggest_filtered_guarded',return_value=v):
        r=t.call(w,laws,pin,qs,i.authority)
        assert not r.actual_current_demand_checked and r.offer is None
        assert not r.execution_permitted and not r.production_admitted
        assert r.features==()
if mode=='package':assert 'frozen_voi_shadow' not in sys.modules
print(json.dumps({'mode':mode,'counts':counts,'parity_sha256':digest.hexdigest(),'foreign_refusals':len(bad),'actual_fixture':x.status,'module':A.__name__,'source':hashlib.sha256(Path(A.__file__).read_bytes()).hexdigest()},sort_keys=True))
