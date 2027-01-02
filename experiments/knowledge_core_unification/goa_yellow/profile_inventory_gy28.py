"""Conservative source-only GOA profiles on exact GY27 and explicit GY28 patch.

No runtime activation or package vendoring. Uses exact prior GY22 AST analyzer
from pinned GY27 tree, never arbitrary working-tree source. GY28 overlay
only the two separately hashed runtime sources; not a claim of publication.
"""
import argparse,ast,hashlib,json,sys,subprocess,re,types
from pathlib import Path
PREFIX='experiments/knowledge_core_unification/goa_yellow'
PKG=PREFIX.replace('/','.')
BASE='8a1a2e933edfc56af5702a544aa6f3b7018e745d'
BASE_TREE='6eabed709c57f2e661a18e40b2202c1008b65aa7'
ANALYZER_SHA='d3d3d1f7b0aab927d6ca30ea714626ccaa982aa1547a02c1522b49c6a21d67c3'
PATCH={
 'large_cardinality_admission':'3c1748c394b8d21326dea05a73d82b0ac1d23cfd462a7184f520fa17efbf2ef5',
 'view_digest_stream':'9bc589525b6c1539e874b3e007a3b555bf76b6a763dfb94906b2f4fe7d4d77cf',
}
HKB_PIN='8cfbb195f8884e46a73074b7478d3adc4c03ca13'
CORE_SHA='68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998'
CHESS_SHA='43025976498c30c432750430b541443b98abcec86aefb27aeb11c0ccf22703cc'

def sha(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def git(repo,*args):return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.DEVNULL)
def analyzer(repo):
    raw=git(repo,'show',BASE+':'+PREFIX+'/profile_inventory_gy22.py')
    assert sha(raw)==ANALYZER_SHA
    mod=types.ModuleType('frozen_profile_ast');mod.__file__='profile_inventory_gy22.py'
    exec(compile(raw,mod.__file__,'exec'),mod.__dict__)
    return mod

def specs(old,streaming):
    p={k:dict(v,external_contracts=old.ROOTS_EXTERNAL[k]) for k,v in old.PROFILES.items()}
    def add(name,roots,scope,external,exclusions=()):
        p[name]=dict(roots=tuple(roots),scope=scope,external_contracts=external,table=(),exclusions=tuple(exclusions))
    actual=['actual pinned HKB core Map/read; caller-complete declared current metadata, no HKB write']
    add('regular_shared_prefix_direct',('regular_prefix','regular_prefix_verify'),
        'Explicit right-regular same-call prefix closure, query_wide=True/min_shared_prefix=2, independently bounded verifier. No fallback/automatic route.',actual)
    add('regular_empty_census_direct',('regular_empty_census',),
        'Explicit current typed empty-slot census only, no semantic impossibility or hypothetical repair. Includes attribution module because common utilities eager.',actual)
    add('regular_why_not_direct',('regular_why_not',),
        'Explicit current enriched why-not (shared or static attribution), requires complete current certificates. No new facts.',actual)
    add('geometry_exact_sparse_direct',('navigation_screen',),
        'Explicit exact_sparse and exact typed candidate read, no production identity. External 64D candidate geometry is a caller hint.',
        actual+['owner-issued actual Orange candidate production interface currently missing; fixture-only hints'])
    add('geometry_complete_overflow_direct',('navigation_overflow_gate',),
        'Explicit complete-only resonance or independently replayed overflow witness, no partial rank or truth claim.',
        actual+['owner-issued candidate producer absent; supplied fixture 64D hint only'])
    exc= (('large_cardinality_admission','view_digest_stream','read_large_cardinality.finish'),) if streaming else ()
    add('large_cardinality_legacy_direct',('large_cardinality_admission',),
        'Explicit current exact bounded local graph-free cardinality legacy digest only. No stream helper in package; explicit stream unavailable/refuses on GY28, no silent fallback.',actual,exc)
    if streaming:
        add('large_cardinality_stream_direct',('large_cardinality_admission',),
            'Explicit memory-priority streaming digest only after certified view. Lazy helper must be packaged; no native, time or byte-cap claim.',actual)
    add('fixture_law_external_issuer',('u16_fixture_issuer','fixture_law_verify'),
        'Controlled original author U16 learner fixture, exact separate provenance/registry and current fit requalification. NOT production policy or empirical law authority.',
        actual+['external original pinned HKB Ultimate source manifest (62 blobs), actual geometry/bench/worlds modules and NumPy (external author dependency), original author learning and externally preissued fixture token'])
    # Full public menu covers new optional API names; same eager coupling.
    p['public_dispatch_full']['scope']='Full public menu: explicit GY26 sparse/overflow + prefix, GY27 why-not + large cardinality'+(' + GY28 streaming lazy helper.' if streaming else '.')
    if streaming:
        add('public_dispatch_legacy_only',('cognitive_menu','fast_menu'),
            'Full public legacy modes except optional streaming helper intentionally not packaged. Streaming request refuses, never falls back.',p['public_dispatch_full']['external_contracts'],exc)
    return p

def source_data(repo,commit,overlay):
    old=analyzer(repo)
    data,tree=old.files_at(repo,commit)
    if overlay:
        assert commit==BASE and git(repo,'rev-parse',commit+'^{tree}').decode().strip()==BASE_TREE
        overlay=Path(overlay)
        for name,expected in PATCH.items():
            raw=(overlay/(name+'.py')).read_bytes();assert sha(raw)==expected
            prev=tree.get(name)
            data[name]=raw;tree[name]=dict(path=PREFIX+'/'+name+'.py',blob=blob(raw),sha256=expected,bytes=len(raw),origin='explicit_overlay',base_blob=prev['blob'] if prev else None)
    if not overlay and commit!=BASE:
        assert all(sha(data[k])==v for k,v in PATCH.items()),'published GY28 source differs from frozen patch; requalify!'
    return old,data,tree

def source_bytes(repo,inventory,record,overlay=None):
    if record.get('origin')=='explicit_overlay':
        if not overlay:raise ValueError('explicit overlay dir required')
        raw=(Path(overlay)/Path(record['path']).name).read_bytes()
    else:raw=git(repo,'show',inventory['commit']+':'+record['path'])
    assert sha(raw)==record['sha256'] and blob(raw)==record['blob']
    return raw

def inventory(repo,commit,overlay,manifest):
    old,data,tree=source_data(repo,commit,overlay)
    streaming='view_digest_stream' in data
    rec=old.graph_records(data);union=set();profiles={}
    for name,p in specs(old,streaming).items():
        allset,parent=old.closure(p,rec);eager,_=old.closure(p,rec,eager=True);union|=allset
        external=[];unresolved=[];dynamic=[];skipped=[]
        for m in sorted(allset):
            for e in rec[m]['edges']:
                item=dict(module=m,**e)
                if old.excluded(p,m,e):skipped.append(item)
                elif e['kind']=='external':external.append(item)
                elif e['kind'].startswith('unresolved'):unresolved.append(item)
            dynamic.extend(dict(module=m,**d) for d in rec[m]['dynamic'])
        testlike=sorted(x for x in allset if re.match(r'^(test_|benchmark_|integration_demo|run_|qualify_)',x))
        if testlike:raise ValueError('test/benchmark dependency '+str(testlike))
        profiles[name]=dict(scope=p['scope'],table=p['table'],roots=p['roots'],modules=sorted(allset),module_count=len(allset),source_bytes=sum(tree[m]['bytes'] for m in allset),eager_modules=sorted(eager),lazy_only=sorted(allset-eager),parents=parent,scc_all=old.scc(allset,rec,p,eager=False),scc_eager=old.scc(eager,rec,p,eager=True),external_imports=external,unresolved_imports=unresolved,dynamic_calls=dynamic,excluded_edges=skipped,testlike=testlike,external_contracts=p['external_contracts'])
    stock={}
    for node in ast.parse(data['native_inventory_abi']).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_PINS' for t in node.targets):
            for module,expected in sorted(ast.literal_eval(node.value).items()):
                path=module.replace('.','/')+'.py';raw=git(repo,'show',commit+':'+path)
                stock[module]=dict(path=path,expected_sha256=expected,tree_sha256=sha(raw),matches=sha(raw)==expected,git_blob=blob(raw))
    assert stock and all(v['matches'] for v in stock.values())
    ext_stock={}
    for p in profiles.values():
        for e in p['external_imports']:
            if e['target'].startswith('ziwago.'):
                path=e['target'].replace('.','/')+'.py'
                try:raw=git(repo,'show',commit+':'+path)
                except subprocess.CalledProcessError:
                    path=e['target'].replace('.','/')+'/__init__.py'
                    try:raw=git(repo,'show',commit+':'+path)
                    except subprocess.CalledProcessError:continue
                ext_stock[e['target']]=dict(path=path,sha256=sha(raw),git_blob=blob(raw),bytes=len(raw))
    manifest_raw=Path(manifest).read_bytes();pins=json.loads(manifest_raw)
    assert pins['commit']==HKB_PIN and len(pins['files'])==62
    return dict(commit=commit,tree=git(repo,'rev-parse',commit+'^{tree}').decode().strip(),
        base_commit=BASE,base_tree=BASE_TREE,overlay=PATCH if overlay else None,
        commit_tree_snapshot=not bool(overlay),prefix=PREFIX,package=PKG,source_count=len(data),
        analyzer_sha256=ANALYZER_SHA,external_hkb_pin=HKB_PIN,external_hkb_core_sha256=CORE_SHA,
        external_chess_sha256=CHESS_SHA,external_manifest_sha256=sha(manifest_raw),
        external_manifest_blobs=pins['files'],profiles=profiles,reviewed_abi_dynamic_targets=stock,
        stock_direct_import_source_pins=ext_stock,abi_scope='Source pin integrity only; actual runtime/owner/bank/executable ABI not qualified.',
        union_module_count=len(union),sources={m:{**tree[m],**rec[m]} for m in sorted(union)})

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--commit',default=BASE);p.add_argument('--overlay');p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    x=inventory(a.repo,a.commit,a.overlay,a.manifest)
    Path(a.output).write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True))
    for k,v in x['profiles'].items():print(k,len(v['eager_modules']),v['module_count'],v['source_bytes'],v['lazy_only'],sorted({e['target'] for e in v['external_imports']}))
if __name__=='__main__':main()
