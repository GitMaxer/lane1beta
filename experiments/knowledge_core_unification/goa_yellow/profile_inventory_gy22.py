"""Read-only pinned GOA source closure inventory; no package rewrite/vendor."""
from __future__ import annotations
import ast,hashlib,json,sys,subprocess,re,argparse
from pathlib import Path
from collections import defaultdict,deque
PREFIX='experiments/knowledge_core_unification/goa_yellow'
PKG='experiments.knowledge_core_unification.goa_yellow'
HERE=Path(__file__).parent
COMMIT='83d1ddd58b744e7b04a0b23083f306ae58b69345'
LOCK='e59332f2222182b12275b44f8d569e60987008825a340ef3a53ce48f80cf6eac'
PROFILES={
 'fast_visible_observed':dict(
     roots=('fast_menu',),
     scope='Restricted exact explicit hkb_visible and observed_fact_only only; shared types, direct qualified APIs; no pickle/full lazy fallback.',
     exclusions=(('fast_menu','cognitive_menu','dispatch'),('fast_menu','path_read','_dispatch_current_explicit'),('law_catalog','nested_reasoning','nested_from_catalog')),
     table=('Actual HKB empirical answer/source support','Observed fact inventory only')),
 'fast_visible_observed_conservative':dict(
     roots=('fast_menu',),
     scope='Conservative closure includes unrelated law_catalog.nested_from_catalog lazy dependency; still excludes full facade fallback; intentionally not minimal fast contract.',
     exclusions=(('fast_menu','cognitive_menu','dispatch'),('fast_menu','path_read','_dispatch_current_explicit')),
     table=('Actual HKB empirical answer/source support','Observed fact inventory only')),
 'fast_lawless_strict':dict(
     roots=('fast_menu',),
     scope='GY22 explicit hkb_visible, observed-only and exact empty-tuple-law strict_path only; path read dependencies available, full facade fallback and unrelated nested catalog function excluded.',
     exclusions=(('fast_menu','cognitive_menu','dispatch'),('law_catalog','nested_reasoning','nested_from_catalog')),
     table=('GY22 lawless strict-path README','Legacy strict path read','Actual HKB empirical answer/source support','Observed fact inventory only')),
 'logical_conditional_core':dict(
     roots=('path_read','qualified_catalog_read','logical_orchestration','samecall_logical_reuse','recursive_portfolio','qualified_right_continuation','headless_audit_only'),
     scope='Direct component entrypoints for strict path, full declared catalog/nested/recursive conditional closure; not public menu or selected-batch/navigation API.',
     table=('Legacy strict path read','Complete observed+conditional derived relation set from full declared catalog','Positive recursive closure')),
 'structural_hypothesis':dict(
     roots=('extraction','fact_compatibility','view_representation_selector','operators','hybrid_clique','root_certificate','component_clique','anytime_cover','incremental_interval','qualified_hybrid_interval','budget_audit','cardinality_topology','maximal_first_check_gate','relaxed_core','direct_relaxed_interval','relaxed_cover_interval','hard_relaxed_cover','disjoint_hard_cover','source_diversity','proposition_diversity','focus_topk','source_set_topk'),
     scope='Direct explicit structural objective modules: generic strict max/maximal/interval, actual pinned topology, relaxed hypotheses and focused alternatives; actual complete current view and audit mandatory.',
     table=('Strict compatibility max/cardinality, maximal alternatives or anytime interval','Relaxed k-plex/QC, source/proposition diversity, focused rank')),
 'source_diagnostics':dict(
     roots=('support_read','qualified_source_read','nested_source_batch','nested_source_cuts','recursive_source_cuts','source_explanation_codec','source_explanation_verify','context_comparison_groups'),
     scope='Direct bounded current conditional source diagnostics/cuts, output-only explanation codec, GY21 context comparisons; not empirical independence or HKB write.',
     table=('Conditional source exclusion/source cuts','Actual HKB empirical answer/source support (separate conditional support operator)','GY21 current context comparison/groups README')),
 'native_readonly_preflight':dict(
     roots=('goa_native','goa_native_bridge','stock_role_transport','stock_role_sequence','nested_handoff','recursive_handoff','source_association','recursive_source_association','selected_acquisition_lane','source_correlation','source_durability','source_refresh','observed_source_contract','live_cut_guard'),
     scope='Read-only no-hard-cap request/lease/role preflight and external association validation; ABI module imported lazily by current stock constructors even without cap, but not instantiated without hard cap. No native consume/run/owner binding in smoke; resource dispatch separate.',
     table=('Native typed 64D handoff and external current fact/event/page/role association integration boundary',)),
 'native_hard_abi_preflight':dict(
     roots=('goa_native','goa_native_bridge','stock_role_transport','stock_role_sequence','nested_handoff','recursive_handoff','source_association','recursive_source_association','selected_acquisition_lane','source_correlation','source_durability','source_refresh','observed_source_contract','live_cut_guard','native_inventory_abi'),
     scope='GY22 optional hard stock inventory ABI cap: same read-only sources plus eager ABI entry; actual external stock modules and count-bearing executable pins mandatory. Source pin check/import only smoke; actual stock runtime ABI unsupported in isolated package.',
     table=('GY22 hard stock inventory ABI guard README','Native typed 64D handoff/current owner association boundary')),
 'law_fit_diagnostic':dict(
     roots=('law_fit_audit',),
     scope='GY22 direct finite fit-panel consistency metadata/audit only, caller actual complete manifests; no learner origin, empirical authority or HKB write.',
     table=('GY22 finite learner-fit consistency diagnostic README',)),
 'public_dispatch_full':dict(
     roots=('cognitive_menu','fast_menu'),
     scope='Full existing public menu and all fallback intents as currently eager imported; no minimal-per-intent claim.',
     table=('All existing public menu intents in GY21 source; static table and README')),
 'native_resource_dispatch_optional':dict(
     roots=('stock_resource',),
     scope='Optional existing stock resource-aware public dispatch, pulls full public menu by current eager imports; no stock activation.',
     table=('Caller resource cap/read-only stock physiology support, not physical energy or truth',)),
}
DYNAMIC_CALLS={'__import__','import_module','spec_from_file_location','module_from_spec','exec','eval','run_path','run_module'}
ROOTS_EXTERNAL={
 'fast_visible_observed':['caller-supplied actual HKB Map and source-pinned read','caller-complete current Law catalog for observed-only'],
 'fast_visible_observed_conservative':['caller-supplied actual HKB Map and source-pinned read','caller-complete current Law catalog'],
 'fast_lawless_strict':['actual current HKB Map and explicit empty-tuple laws for legacy strict path','actual source-pinned binding and caller complete catalog for visible/observed branches'],
 'logical_conditional_core':['actual pinned HKB Map/read and caller complete typed Law catalog','no HKB package vendored'],
 'structural_hypothesis':['actual current HKB Map/read binding where required','complete bounded view; no HKB/global geometry copy'],
 'source_diagnostics':['actual pinned Map/read, complete caller Laws and current scopes'],
 'native_readonly_preflight':['actual pinned HKB Map','separate external current owner/acquisition Event/Page/role/lane authority','native stock Python dependencies only for corresponding lazy runtime methods; no physical action'],
 'native_hard_abi_preflight':['actual pinned HKB Map and complete current owner/acquisition authority','actual external ziWago stock modules exactly matching reviewed source and loaded executable ABI','no hard ABI runtime qualification in isolated source-only smoke'],
 'law_fit_diagnostic':['actual pinned HKB Map/read and caller complete fit scope manifests/actual laws','unbound/stale metadata not current learner authority'],
 'public_dispatch_full':['actual pinned HKB Map/read and explicit intent-specific caller authority/candidate batch'],
 'native_resource_dispatch_optional':['external current stock physiology/resource observation and owner verification','actual pinned HKB Map/read'],
}
def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args])
def files_at(repo,commit):
    raw=git(repo,'ls-tree','-r','-z',commit,PREFIX).decode();out={};tree={}
    for item in raw.split('\0'):
        if not item:continue
        header,path=item.split('\t',1);mode,kind,blob=header.split()
        rel=path[len(PREFIX)+1:]
        if '/' in rel or not rel.endswith('.py'):continue
        name=rel[:-3];data=git(repo,'show',commit+':'+path)
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==blob
        out[name]=data;tree[name]=dict(path=path,blob=blob,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
    return out,tree
def resolve_absolute(name,available):
    for prefix in (PKG+'.','goa_yellow.'):
        if name.startswith(prefix):
            root=name[len(prefix):].split('.')[0]
            return ('local',root,'qualified_absolute') if root in available else ('unresolved_local',name,'qualified_absolute')
    if name in (PKG,'goa_yellow'):return ('local','__init__','qualified_absolute')
    top=name.split('.')[0]
    if top in available:return ('local',top,'standalone_absolute')
    return ('stdlib' if top in sys.stdlib_module_names else 'external',name,'absolute')

class Imports(ast.NodeVisitor):
    def __init__(self,module,available):
        self.module=module;self.available=available;self.functions=[];self.guards=[];self.edges=[];self.dynamic=[]
    def add(self,node,kind,target,style):
        self.edges.append(dict(line=node.lineno,kind=kind,target=target,style=style,lazy=bool(self.functions),function='.'.join(self.functions),conditions=tuple(self.guards)))
    def visit_Import(self,node):
        for alias in node.names:self.add(node,*resolve_absolute(alias.name,self.available))
    def visit_ImportFrom(self,node):
        if not node.level:
            if node.module in (PKG,'goa_yellow'):
                for alias in node.names:
                    if alias.name in self.available:self.add(node,'local',alias.name,'qualified_package')
                    else:self.add(node,'local','__init__','qualified_package_attribute')
            elif node.module is not None:self.add(node,*resolve_absolute(node.module,self.available))
        elif node.level==1:
            if node.module:
                top=node.module.split('.')[0]
                self.add(node,'local' if top in self.available else 'unresolved_local',top,'relative')
            else:
                for a in node.names:self.add(node,'local' if a.name in self.available else 'unresolved_local',a.name,'relative_package')
        else:self.add(node,'unresolved_relative','.'*node.level+(node.module or ''),'parent_relative')
    def visit_FunctionDef(self,node):
        # Decorators/default expressions execute at definition, but imports
        # inside function body execute lazily. Capture dynamic calls there too.
        for x in node.decorator_list:self.visit(x)
        self.visit(node.args)
        if node.returns is not None:self.visit(node.returns)
        self.functions.append(node.name)
        for x in node.body:self.visit(x)
        self.functions.pop()
    visit_AsyncFunctionDef=visit_FunctionDef
    def visit_If(self,node):
        self.visit(node.test);condition=ast.unparse(node.test)[:120]
        self.guards.append('if '+condition)
        for x in node.body:self.visit(x)
        self.guards.pop();self.guards.append('else '+condition)
        for x in node.orelse:self.visit(x)
        self.guards.pop()
    def visit_Try(self,node):
        self.guards.append('try')
        for x in node.body:self.visit(x)
        self.guards.pop()
        for h in node.handlers:
            self.guards.append('except '+(ast.unparse(h.type) if h.type else 'all'))
            for x in h.body:self.visit(x)
            self.guards.pop()
        for x in node.orelse+node.finalbody:self.visit(x)
    def visit_Call(self,node):
        name=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else ''
        if name in DYNAMIC_CALLS:
            value=node.args[0].value if node.args and isinstance(node.args[0],ast.Constant) and type(node.args[0].value) is str else None
            self.dynamic.append(dict(line=node.lineno,call=name,literal=value,function='.'.join(self.functions),lazy=bool(self.functions),conditions=tuple(self.guards)))
            if name in ('__import__','import_module') and value:
                if value.startswith('.') and not value.startswith('..'):
                    module=value[1:].split('.')[0];self.add(node,'local' if module in self.available else 'unresolved_local',module,'dynamic_literal')
                else:self.add(node,*resolve_absolute(value,self.available))
        self.generic_visit(node)

def graph_records(data):
    out={}
    for m,raw in data.items():
        visitor=Imports(m,set(data));visitor.visit(ast.parse(raw,filename=m+'.py'))
        out[m]=dict(edges=visitor.edges,dynamic=visitor.dynamic)
    return out
def excluded(profile,module,e):
    return any(module==a and e['target']==b and e['function']==f for a,b,f in profile.get('exclusions',()))
def closure(profile,records,*,eager=False):
    roots=('__init__',)+tuple(profile['roots']);seen=set(roots);queue=deque(roots);parent={m:None for m in roots}
    while queue:
        m=queue.popleft()
        if m not in records:raise ValueError('missing profile root/dependency: '+m)
        for e in records[m]['edges']:
            if e['kind']!='local' or (eager and e['lazy']) or excluded(profile,m,e):continue
            u=e['target']
            if u not in seen:seen.add(u);parent[u]=(m,e['line'],e['style']);queue.append(u)
    return seen,parent
def scc(nodes,records,profile,*,eager):
    idx={};low={};stack=[];on=set();result=[]
    def visit(v):
        idx[v]=low[v]=len(idx);stack.append(v);on.add(v)
        for e in records[v]['edges']:
            w=e['target']
            if e['kind']!='local' or w not in nodes or excluded(profile,v,e) or (eager and e['lazy']):continue
            if w not in idx:visit(w);low[v]=min(low[v],low[w])
            elif w in on:low[v]=min(low[v],idx[w])
        if low[v]==idx[v]:
            group=[]
            while True:
                w=stack.pop();on.remove(w);group.append(w)
                if w==v:break
            if len(group)>1 or any(e['kind']=='local' and e['target']==v and not excluded(profile,v,e) and (not eager or not e['lazy']) for e in records[v]['edges']):result.append(sorted(group))
    for m in sorted(nodes):
        if m not in idx:visit(m)
    return sorted(result)
def inventory(repo,commit):
    data,tree=files_at(repo,commit);records=graph_records(data);union=set();profiles={}
    for name,p in PROFILES.items():
        allset,parent=closure(p,records);eager,_=closure(p,records,eager=True);union|=allset
        external=[];unresolved=[];dynamic=[];skipped=[]
        for m in sorted(allset):
            for e in records[m]['edges']:
                item=dict(module=m,**e)
                if excluded(p,m,e):skipped.append(item)
                elif e['kind']=='external':external.append(item)
                elif e['kind'].startswith('unresolved'):unresolved.append(item)
            dynamic.extend(dict(module=m,**d) for d in records[m]['dynamic'])
        testlike=sorted(x for x in allset if re.match(r'^(test_|benchmark_|integration_demo|run_|qualify_)',x))
        profiles[name]=dict(scope=p['scope'],table=p['table'],roots=p['roots'],modules=sorted(allset),module_count=len(allset),source_bytes=sum(tree[m]['bytes'] for m in allset),
                            eager_modules=sorted(eager),lazy_only=sorted(allset-eager),parents=parent,
                            scc_all=scc(allset,records,p,eager=False),scc_eager=scc(eager,records,p,eager=True),
                            external_imports=external,unresolved_imports=unresolved,dynamic_calls=dynamic,excluded_edges=skipped,testlike=testlike,
                            external_contracts=ROOTS_EXTERNAL[name])
    abi=ast.parse(data['native_inventory_abi']);stock={}
    for node in abi.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_PINS' for t in node.targets):
            pins=ast.literal_eval(node.value)
            for module,expected in sorted(pins.items()):
                path=module.replace('.','/')+'.py'
                raw=git(repo,'show',commit+':'+path)
                stock[module]=dict(path=path,expected_sha256=expected,tree_sha256=hashlib.sha256(raw).hexdigest(),
                                   matches=hashlib.sha256(raw).hexdigest()==expected,
                                   git_blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest())
    if not stock:raise ValueError('reviewed ABI _PINS missing')
    table=git(repo,'show',commit+':'+PREFIX+'/GOA_STATIC_ADMISSIBILITY_TABLE.md');readme=git(repo,'show',commit+':'+PREFIX+'/README.md')
    return dict(commit=commit,tree=git(repo,'rev-parse',commit+'^{tree}').decode().strip(),prefix=PREFIX,package=PKG,source_count=len(data),table_sha256=hashlib.sha256(table).hexdigest(),readme_sha256=hashlib.sha256(readme).hexdigest(),
                profiles=profiles,reviewed_abi_dynamic_targets=stock,abi_dynamic_scope='NativeInventoryABI imports only names in reviewed literal _PINS iteration; static source match is not loaded executable/owner/runtime qualification',union_module_count=len(union),sources={m:{**tree[m],**records[m]} for m in sorted(union)})
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repo',required=True);parser.add_argument('--commit',default=COMMIT);parser.add_argument('--output',default=str(HERE/'PROFILE_GY22_INVENTORY.json'));args=parser.parse_args()
    assert hashlib.sha256((HERE/'PROFILE_GY22_PROTOCOL.md').read_bytes()).hexdigest()==LOCK
    x=inventory(args.repo,args.commit);Path(args.output).write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True))
    for n,p in x['profiles'].items():print(n,p['module_count'],p['source_bytes'],'eager',len(p['eager_modules']),'lazy',len(p['lazy_only']),'SCC',p['scc_all'],'ext',sorted({e['target'] for e in p['external_imports']}),'unresolved',len(p['unresolved_imports']),'dynamic',len(p['dynamic_calls']),'testlike',p['testlike'])
if __name__=='__main__':main()
