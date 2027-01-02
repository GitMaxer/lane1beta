"""Public GOA transfer qualification on unchanged upstream U16 Map fixtures."""
import os,sys,json,hashlib,importlib.util,unittest
from pathlib import Path
from itertools import combinations
from dataclasses import replace
from collections import deque,Counter
HERE=Path(__file__).parent
LOCK='ae43f0bf0e3170df5e6b8c5015c811d1f2a0e4975415c9959c46d1ef982d5e5c'
CAPS=(0,64,256,1024,4096,32768,131072)
OWNER='external_graph_transfer'
REF=Path(os.environ.get('GOA_U16_REFERENCE','/workspace/shared/goa_native/u16_transfer_reference'))
def load():
    pins=json.loads((REF/'pins.json').read_text())
    for item in pins:
        p=REF/item['p'];raw=p.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==item['sha']
    sys.path.insert(0,str(REF))
    if __package__:
        from . import cognitive_menu as menu
        from .extraction import GraphRequest
        from .hkb_direct import bind_hkb_read
    else:
        snapshot=Path(os.environ.get('GOA_PIPELINE_SNAPSHOT',str(HERE/'pipeline_snapshot')))
        sys.path.insert(0,str(snapshot/'experiments/knowledge_core_unification'))
        from goa_yellow import cognitive_menu as menu
        from goa_yellow.extraction import GraphRequest
        from goa_yellow.hkb_direct import bind_hkb_read
    import hkb
    from experiments.worlds import generate
    binding=bind_hkb_read(hkb.read)
    spec=importlib.util.spec_from_file_location('upstream_scope_fixture',REF/'tests/test_hkb.py')
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return hkb,menu,GraphRequest,binding,module,generate

def cases(module,generate):
    found={}
    def add(name,w,scope,subject,depth=1,subjects=None,focus=None,kind='chess'):
        if subjects is None:subjects=tuple(sorted({f.subject for f in w.facts if f.scope==scope})) or (subject,)
        key=(w.version,scope,subject,depth,subjects,focus,kind)
        if key in found:found[key]['aliases'].append(name);return
        found[key]=dict(name=name,aliases=[name],world=w,scope=scope,subjects=subjects,depth=depth,focus=focus,kind=kind)
    for i,q in enumerate(module.BUNDLE['queries']):add('chess.json/query'+str(i),module.W,q['scope'],q['subject'],focus=(q['subject'],q['head']))
    orig=module.read;observed=[]
    names=('test_source_regression','test_learning_sources_cannot_confirm','test_dependent_mismatch','test_missing_path','test_multiple_independent_witnesses','test_conflicting_head_and_premise','test_membership_is_open','test_set_paths_and_budget','test_two_laws')
    for name in names:
        def observer(world,laws,scope,subject,*a,**kw):
            ans=orig(world,laws,scope,subject,*a,**kw);observed.append((name,world,scope,subject,laws,ans.status));return ans
        module.read=observer
        try:getattr(module.ScopeTests(name),name)()
        finally:module.read=orig
    for name,w,scope,subject,laws,status in observed:
        # Keep exact upstream Map untouched. Focus any observed conflicting
        # slot in this actual scope, else original law head.
        slots={}
        for f in w.facts:
            if f.scope==scope and w.schema[f.role].functional:slots.setdefault((f.subject,f.role),set()).add(f.obj)
        conflicts=tuple(sorted(k for k,v in slots.items() if len(v)>1))
        focus=conflicts[0] if conflicts else (subject,laws[0].head)
        add('ScopeTests/'+name+'/'+status,w,scope,subject,focus=focus)
    split=generate(1000,1701);w=split.visible;hidden=split.hidden[0]
    # Original upstream world and hidden-first seed, no hidden row added.
    # Also explicit local query shapes over original visible vocabulary.
    for depth in (1,2,3):add(f'GeometryTests/hidden-first/depth{depth}',w,hidden.scope,hidden.subject,depth,(hidden.subject,),kind='generated')
    scope=sorted(split.vocab)[0];seed=split.vocab[scope][0]
    for depth in (1,2,3):add(f'GeometryTests/train-first/depth{depth}',w,scope,seed,depth,(seed,),kind='generated')
    add('GeometryTests/8-seeds/depth2',w,scope,seed,2,tuple(split.vocab[scope][:8]),kind='generated')
    add('GeometryTests/9-seeds/refusal',w,scope,seed,2,tuple(split.vocab[scope][:9]),kind='seed_refusal')
    add('GeometryTests/unknown-seed/refusal',w,scope,seed,1,('__missing_seed__',),kind='seed_refusal')
    return list(found.values()),observed

def oracle_view(w,scope,subjects,roles,depth):
    # independent full-fixture scan only for external oracle; not part of
    # measured public query execution or charged work.
    byslot={}
    for f in w.facts:
        if f.scope==scope:byslot.setdefault((f.subject,f.role),[]).append(f)
    seen=set(subjects);queue=deque((s,0) for s in subjects);rows={};slots={}
    while queue:
        s,d=queue.popleft()
        if d>=depth:continue
        for role in roles:
            r=w.schema[role]
            if w.entities.get(s)!=r.domain:continue
            fs=byslot.get((s,role),[]);ids=tuple(sorted(f.key for f in fs))
            status='missing' if not fs else 'conflict' if r.functional and len({f.obj for f in fs})>1 else 'observed'
            slots[s,role]=(status,ids,r.functional)
            for f in fs:
                rows[f.key]=f
                if f.obj not in seen:seen.add(f.obj);queue.append((f.obj,d+1))
    return rows,slots
def oracle_graph(w,rows):
    ids=tuple(sorted(rows));positive=set();hard=set();adj={k:set() for k in ids}
    for x,y in combinations(ids,2):
        a,b=rows[x],rows[y];pair=frozenset((x,y))
        if (a.subject,a.role,a.obj)==(b.subject,b.role,b.obj):compatible=True
        elif a.subject==b.subject and a.role==b.role and w.schema[a.role].functional:
            hard.add(pair);compatible=False
        else:
            compatible=a.source==b.source and (a.subject==b.subject or
                (a.obj==b.subject and w.schema[a.role].target==w.schema[b.role].domain) or
                (b.obj==a.subject and w.schema[b.role].target==w.schema[a.role].domain))
        if compatible:positive.add(pair);adj[x].add(y);adj[y].add(x)
    return ids,positive,hard,adj
def valid(ws,positive,hard,kind):
    if len(set(ws))!=len(ws):return False
    pairs=tuple(frozenset(x) for x in combinations(ws,2))
    if any(p in hard for p in pairs):return False
    if kind=='clique':return all(p in positive for p in pairs)
    s=len(ws);d=[sum(p in positive and a in p for p in pairs) for a in ws]
    return all(x>=s-3 for x in d) if kind=='k3' else all(3*x>=2*(s-1) for x in d)
def oracle_optima(ids,positive,hard,adj,rows,focus):
    n=len(ids);maxima={k:0 for k in ('clique','k3','qc')};maximal=set();focus_best={}
    if n<=16:
        for mask in range(1<<n):
            ws=tuple(ids[i] for i in range(n) if mask>>i&1)
            for kind in maxima:
                if valid(ws,positive,hard,kind):maxima[kind]=max(maxima[kind],len(ws))
            if valid(ws,positive,hard,'clique'):
                if not any(all(v in adj[x] for x in ws) for v in ids if v not in ws):maximal.add(frozenset(ws))
                if focus is not None:
                    values={rows[x].obj for x in ws if (rows[x].subject,rows[x].role)==focus}
                    if len(values)==1:
                        obj=next(iter(values));focus_best[obj]=max(focus_best.get(obj,0),len(ws))
        return maxima,maximal,focus_best,'exhaustive'
    if hard or max(map(len,adj.values()),default=0)>2:return {k:None for k in maxima},None,{},'unsupported_large_shape'
    # Actual published permutation graph induced subview has degree<=2 and
    # no hard conflicts. Components are paths/cycles; max QC needs cycle3/4,
    # k3 size5 requires all degree2 (5-cycle), size4 iff two disjoint edges.
    visited=set();cycles=set()
    for x in ids:
        if x in visited:continue
        comp={x};queue=[x]
        while queue:
            u=queue.pop()
            for v in adj[u]-comp:comp.add(v);queue.append(v)
        visited|=comp
        if all(len(adj[u])==2 for u in comp):cycles.add(len(comp))
    triangles=set()
    for x in ids:
        for y,z in combinations(adj[x],2):
            if z in adj[y]:triangles.add(frozenset((x,y,z)))
    maximal|=triangles
    for e in positive:
        if not any(e<t for t in triangles):maximal.add(e)
    maximal|={frozenset((x,)) for x in ids if not adj[x]}
    if not ids:maximal.add(frozenset())
    maxima['clique']=3 if 3 in cycles else 2 if positive else min(1,n)
    maxima['qc']=4 if 4 in cycles else 3 if 3 in cycles else 2 if positive else min(1,n)
    matching=any(not a&b for a,b in combinations(positive,2))
    maxima['k3']=5 if 5 in cycles else 4 if matching else min(3,n)
    return maxima,maximal,{},'degree2_exact'
def view_check(view,rows,slots):
    assert view.complete
    assert {e.id for e in view.edges}==set(rows)
    for e in view.edges:
        f=rows[e.id];assert (e.subject,e.predicate,e.object,e.source,e.context)==(f.subject,f.role,f.obj,f.source,f.scope)
    actual={(s.subject,s.predicate):(s.status,s.edge_ids,s.functional) for s in view.slots}
    assert actual==slots

def arms(menu,q,focus):
    result=[]
    def add(p,methods,build='view_selected'):
        for method in methods:result.append((p+':'+method,menu.GraphIntent(q,p,method),dict(build_mode=build)))
    add('maximum_compatibility',('reference_color','reference_plain','static_color','independent_certificate'))
    result.append(('maximum_compatibility:static_selected',menu.GraphIntent(q,'maximum_compatibility','static_color'),dict(build_mode='selected')))
    add('compatibility_interval',('escrow_cover',));add('compatibility_interval',('incremental_partition','hybrid_three'),'selected')
    add('maximal_compatibility',('pivot','degeneracy_pivot','component'))
    add('kplex_hypothesis',('reference','pruned'));add('quasiclique_hypothesis',('reference','pruned'))
    add('kplex_interval',('direct_cover','weighted_cover','hard_cover','disjoint_cover'));add('quasiclique_interval',('direct_cover','weighted_cover','hard_cover','disjoint_cover'))
    result.append(('maximum_compatibility:cardinality_topology',menu.CardinalityIntent(q),{}))
    result.append(('maximal_compatibility:guarded_topology',menu.MaximalTopologyIntent(q,output_limit=16),{}))
    if focus and focus[0] in q.subjects and focus[1] in q.roles:
        for mode in ('topology','forced_source','forced_full'):result.append(('focus:'+mode,menu.FocusTopKIntent(q,focus,top_k=3,method=mode),{}))
    return result

def grade(x,name,oracle,focus):
    ids,positive,hard,adj,rows,slots,maxima,maximal,focus_best=oracle;r=x.result
    if r is None:return False,False,None,None,0
    assert x.query_view is not None;view_check(x.query_view,rows,slots)
    prefix,method=name.split(':');L=U=None;count=0;exact=complete=False
    def witness(ws,kind):
        assert set(ws)<=set(ids) and valid(ws,positive,hard,kind),(name,ws)
    if prefix=='focus':
        assert r.epistemic_kind=='competing_structural_hypotheses'
        for a in r.alternatives:
            witness(a.witness,'clique');assert {rows[k].obj for k in a.witness if (rows[k].subject,rows[k].role)==focus}=={a.object}
            assert a.sources==tuple(sorted({rows[k].source for k in a.witness})) and a.cardinality<=focus_best[a.object]<=a.upper_bound
            if a.conditional_optimal:assert a.cardinality==focus_best[a.object]
        count=len(r.alternatives);complete=r.ranking_complete;exact=complete
        if complete:assert tuple(a.object for a in r.alternatives)==tuple(sorted(focus_best,key=lambda o:(-focus_best[o],o))[:3])
        assert x.independently_certified==complete
        return True,exact,None,None,count
    if prefix=='maximum_compatibility':
        if method=='cardinality_topology':ws=r.witness;U=r.upper_bound;complete=r.independently_optimal
        else:
            s=r.search if hasattr(r,'search') else r;ws=s.witness;U=s.upper_bound;complete=s.complete
            if method=='independent_certificate':assert maxima['clique'] is None or maxima['clique']<=r.independent_upper
        kind='clique';L=len(ws);witness(ws,kind)
    elif prefix=='compatibility_interval':
        kind='clique'
        if method=='escrow_cover':L=r.audit.lower;U=r.audit.upper;mask=r.result.clique
        elif method=='incremental_partition':L=r.lower;U=r.upper;mask=r.state.best
        else:
            if r.final is None:return False,False,None,None,0
            L=r.final.lower;U=r.final.upper;mask=r.final.state.best
        ws=tuple(ids[i] for i in range(len(ids)) if mask>>i&1);assert len(ws)==L;witness(ws,kind);complete=L==U
    elif prefix=='maximal_compatibility':
        s=r.result if method=='component' else r
        ws=s.witnesses;seen=set()
        for w in ws:
            witness(w,'clique');assert frozenset(w) not in seen
            assert not any(all(v in adj[y] for y in w) for v in ids if v not in w)
            seen.add(frozenset(w))
        complete=s.complete;count=len(ws)
        if complete and maximal is not None:assert seen==maximal
        return bool(count) or complete,complete,None,None,count
    elif prefix.endswith('_interval'):
        kind='k3' if prefix.startswith('kplex') else 'qc';L=r.L;U=r.U;complete=r.independently_optimal
        ws=r.lower.search.witness if hasattr(r.lower,'search') else r.lower.witness
        assert r.epistemic_kind=='hypothesis';witness(ws,kind);assert len(ws)==L
    else:
        kind='k3' if prefix.startswith('kplex') else 'qc';s=r.search if hasattr(r,'search') else r
        assert s.epistemic_kind=='hypothesis';ws=s.witness;witness(ws,kind);L=len(ws);U=s.upper_bound;complete=s.complete
        expected=tuple((a,b) for a,b in combinations(ws,2) if frozenset((a,b)) not in positive);assert s.missing_pairs==expected
    truth=maxima[kind]
    if truth is not None:
        assert L<=truth<=U,(name,L,truth,U)
        if complete or x.independently_certified:assert L==truth,(name,L,truth,U)
        exact=L==truth
    return True,exact,L,U,count
def main():
    assert hashlib.sha256((HERE/'UPSTREAM_GRAPH_PIPELINE_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    hkb,menu,GraphRequest,binding,module,generate=load();cs,observed=cases(module,generate);records=[];violations=[];manifest=[]
    for c in cs:
        w=c['world'];scope=c['scope'];subjects=c['subjects'];roles=tuple(r.name for r in w.roles);focus=c['focus'];depth=c['depth'];version=w.version
        q=GraphRequest(OWNER,version,scope,roles,depth,subjects=subjects,expected_scope_version=w.scope_versions.get(scope))
        rows,slots=oracle_view(w,scope,subjects,roles,depth);ids,pos,hard,adj=oracle_graph(w,rows)
        maxima,maximal,focus_best,oracle_kind=oracle_optima(ids,pos,hard,adj,rows,focus);oracle=(ids,pos,hard,adj,rows,slots,maxima,maximal,focus_best)
        manifest.append(dict(name=c['name'],aliases=c['aliases'],version=version,scope=scope,subjects=subjects,depth=depth,kind=c['kind'],focus=focus,expected_rows=len(rows),edges=len(pos),hard=len(hard),oracle=oracle_kind,maxima=maxima,maximal_count=len(maximal) if maximal is not None else None,focus_best=focus_best))
        for cap in CAPS:
            for name,intent,options in arms(menu,q,focus):
                try:
                    x=menu.dispatch(w,intent,budget=cap,hkb_binding=binding,**options)
                    assert x.charged<=cap and w.version==version and not x.execution_permitted
                    if c['kind']=='seed_refusal' or scope not in w.scope_versions:
                        assert x.result is None
                    if name.startswith('focus:') and (focus not in slots or slots[focus][0]!='conflict'):
                        assert x.result is None
                    ok,exact,L,U,count=grade(x,name,oracle,focus)
                    breakdown=vars(x.work) if x.work else None
                    if x.work:assert x.charged==x.work.total
                    elif x.result is not None and name.startswith(('focus:','kplex_interval:','quasiclique_interval:')):assert x.charged==x.query_view.cost.work_units+x.result.work
                    records.append(dict(case=c['name'],kind=c['kind'],n=len(ids),cap=cap,mode=name,status=x.status,reason=x.reason,ok=ok,exact=exact,cert=x.independently_certified,L=L,U=U,count=count,charged=x.charged,breakdown=breakdown))
                except Exception as e:
                    violations.append(dict(case=c['name'],cap=cap,mode=name,error=repr(e)))
    # Actual stale revision from observed upstream variant; no synthetic edit.
    stale=next(w for _,w,_,_,_,_ in observed if w.version!=module.W.version)
    q=GraphRequest(OWNER,module.W.version,'Б',tuple(r.name for r in module.W.roles),subjects=('конь',),expected_scope_version=module.W.scope_versions['Б'])
    for name,intent,options in arms(menu,q,('конь','материал_фигуры')):
        try:
            x=menu.dispatch(stale,intent,budget=131072,hkb_binding=binding,**options)
            assert x.result is None and not x.execution_permitted and x.charged<=131072
        except Exception as e:violations.append(dict(case='stale_revision',mode=name,error=repr(e)))
    for i in (menu.GraphIntent(q,'kplex_interval','direct_cover'),menu.FocusTopKIntent(q,('конь','материал_фигуры'))):
        for b in (None,replace(binding)):
            x=menu.dispatch(module.W,i,budget=131072,hkb_binding=b);assert x.result is None and x.status=='refused' and not x.execution_permitted
    out=dict(manifest=manifest,observed_calls=[(name,w.version,scope,sub,status) for name,w,scope,sub,laws,status in observed],records=records,violations=violations)
    (HERE/os.environ.get('GOA_PIPELINE_RESULT','UPSTREAM_GRAPH_PIPELINE_BENCHMARK.json')).write_text(json.dumps(out,ensure_ascii=False,separators=(',',':')))
    print('cases',len(cs),'calls',len(observed),'records',len(records),'violations',len(violations));print(violations[:8])
if __name__=='__main__':main()
