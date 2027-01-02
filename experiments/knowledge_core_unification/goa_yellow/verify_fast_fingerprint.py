"""Cross-process exact stock-resource canonical metadata parity."""
import sys,os,json,subprocess,pickle,hashlib
from pathlib import Path
from dataclasses import dataclass
HERE=Path(__file__).parent
BASE=Path(os.environ['GOA_COLD_SNAPSHOT'])
FAST=Path(os.environ['GOA_FAST_SNAPSHOT'])
REF=Path(os.environ['GOA_U16_REFERENCE'])
def child(which):
    snap=BASE if which=='original' else FAST
    sys.path.insert(0,str(snap/'experiments/knowledge_core_unification'));sys.path.insert(0,str(REF))
    import hkb
    from goa_yellow import cognitive_menu as m,stock_resource as stock
    from goa_yellow.extraction import GraphRequest,NavigationBatch,NavigationSeed
    from goa_yellow.navigation_read import NavigationIntent
    from goa_yellow.proofs import Query
    from goa_yellow.hkb_direct import bind_hkb_read
    from goa_yellow.law_catalog import caller_catalog_pin,issue_law_catalog,CatalogBudget
    from goa_yellow.fact_dispatch import FactOnlyQuery
    bundle=json.loads((REF/'examples/chess.json').read_text());w=hkb.Map.load(bundle['map']);laws=tuple(hkb.Law.load(x) for x in bundle['laws'])
    owner='owner';scope='Б';subject='конь';b=bind_hkb_read(hkb.read)
    q=GraphRequest(owner,w.version,scope,('замена',),subjects=(subject,),expected_scope_version=w.scope_versions[scope])
    cue=(1.,)+(0.,)*63;navq=GraphRequest(owner,w.version,scope,('замена',),cue=cue,active_zones=(0,),expected_scope_version=w.scope_versions[scope])
    batch=NavigationBatch(owner,w.version,scope,(NavigationSeed(subject,0,cue),))
    items=[(mode,m.RelationIntent(owner,w.version,scope,Query(subject,laws[0].head),laws,mode=mode),None)
           for mode in ('strict_path','hkb_visible','support_scalar','support_masked','support_blockers','obligation_plan')]
    items += [('graph',m.GraphIntent(q),None),('navigation',NavigationIntent(navq),batch)]
    raw_hash=stock._hash;captured=[]
    def record(x):
        raw=json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
        digest=raw_hash(x);assert digest==hashlib.sha256(raw).hexdigest();captured.append(raw.hex());return digest
    stock._hash=record
    digests=[]
    for name,i,n in items:
        before=len(captured);d=stock.intent_fingerprint(i,n);assert len(captured)==before+1
        digests.append((name,d,captured[-1]))
    @dataclass(frozen=True)
    class Derived(m.RelationIntent):pass
    pin,_=caller_catalog_pin(b,w,laws,owner=owner,context=scope)
    cat=issue_law_catalog(b,w,laws,pin,CatalogBudget(max_work_units=100000)).catalog
    forbidden=(Derived(owner,w.version,scope,Query(subject,laws[0].head),laws),
               m.ObservationIntent(pin,cat,FactOnlyQuery(subject,laws[0].head,'observed_fact_only')),
               m.ResourceHint(owner,w.version,256,0),m.GraphWork(),m.CognitiveResult('fact',owner,w.version,scope,1,1,'x','x'))
    rejected=[]
    for i in forbidden:
        try:stock.intent_fingerprint(i)
        except ValueError as e:rejected.append((type(i).__name__,str(e)))
        else:raise AssertionError('broadened resource type acceptance')
    aliases=[]
    for name in ('ResourceHint','RelationIntent','ObservationIntent','GraphWork','CognitiveResult'):
        cls=getattr(m,name);aliases.append((name,cls.__module__,cls.__qualname__,pickle.dumps(cls,protocol=4).hex()))
    if which=='modified':
        from goa_yellow import fast_menu as f
        assert all(getattr(f,name) is getattr(m,name) for name,_,_,_ in aliases)
    return dict(digests=digests,rejected=rejected,aliases=aliases)
def main():
    script=str(Path(__file__).resolve())
    original=json.loads(subprocess.run([sys.executable,script,'--child','original'],check=True,capture_output=True,text=True).stdout)
    modified=json.loads(subprocess.run([sys.executable,script,'--child','modified'],check=True,capture_output=True,text=True).stdout)
    assert original==modified
    Path(os.environ.get('GOA_FAST_RESULT',str(HERE/'FAST_FINGERPRINT_PARITY.json'))).write_text(json.dumps(original,separators=(',',':')))
    print('identical canonical bytes/digests',len(original['digests']),'rejected exact types',len(original['rejected']),'legacy aliases/pickle bytes',len(original['aliases']))
if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(child(sys.argv[-1])))
    else:main()
