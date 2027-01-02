"""Fresh actual author HKB calls + generated single-answer objective panel."""
import importlib.util,sys,json,hashlib,os,random
from pathlib import Path
from .observed_sufficient import ObservedSufficientTask,read_observed_sufficient,OBJECTIVE,MODES
from .proofs import Query
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .logical_orchestration import LogicalTask
from .samecall_logical_reuse import orchestrate_reused

SEEDS=(921139,921157);JUNK_COUNTS=(0,16,64);CAPS=(128,512,10000);OWNER='observed_sufficient_test'
FAMILIES=('observed_consistent','observed_competing','observed_conflict','missing_flat','missing_nested','missing_conflict','missing_unknown','missing_no_laws','truncated')

def load_author(reference):
    pins=json.loads((reference/'pins.json').read_text())
    for item in pins:
        raw=(reference/item['p']).read_bytes();assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==item['sha']
    sys.path.insert(0,str(reference));import hkb
    import experiments
    if str(reference/'experiments') not in experiments.__path__:experiments.__path__.append(str(reference/'experiments'))
    spec=importlib.util.spec_from_file_location('goa_observed_author_fixture',reference/'tests/test_hkb.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return hkb,bind_hkb_read(hkb.read),m

def author_cases(m):
    rows=[]
    for i,q in enumerate(m.BUNDLE['queries']):rows.append((f'chess.json/query{i}',m.W,(m.RULE,),q['scope'],q['subject'],q['head'],'bundle'))
    orig=m.read
    names=('test_source_regression','test_learning_sources_cannot_confirm','test_dependent_mismatch','test_missing_path','test_multiple_independent_witnesses','test_conflicting_head_and_premise','test_membership_is_open','test_set_paths_and_budget','test_two_laws')
    for name in names:
        def observer(world,laws,scope,subject,*a,**kw):
            ans=orig(world,laws,scope,subject,*a,**kw);rows.append(('ScopeTests/'+name,world,tuple(laws),scope,subject,laws[0].head,ans.status));return ans
        m.read=observer
        try:getattr(m.ScopeTests(name),name)()
        finally:m.read=orig
    # Exact original worlds/laws/query unchanged; dedup repeated calls with
    # same declaration/identity, retaining original author production labels.
    found={}
    for name,w,laws,scope,subject,head,status in rows:
        key=(w.version,tuple(laws),scope,subject,head)
        if key in found:found[key]['aliases'].append((name,status));continue
        found[key]=dict(name=name,aliases=[(name,status)],world=w,laws=laws,scope=scope,subject=subject,head=head,panel='author',family='author',junk=None,seed=None)
    return list(found.values())

def generated(h,seed,junk,family):
    rng=random.Random(seed*17+junk);values=list('bcd');rng.shuffle(values);b,c,d=values;entities={x:'T' for x in 'abcdz'}
    roles=[h.Role('head','T','T',True),h.Role('step','T','T',False),h.Role('other','T','T',False),h.Role('leaf','T','T',False),h.Role('dep','T','T',False)]
    laws=[];facts=[h.Fact('scope_exists','C','z','step','z','outside')]
    def add(key,pred,obj,source='s'):facts.append(h.Fact(key,'C','a',pred,obj,source))
    if family!='missing_no_laws':laws.append(h.Law('main',('dep',) if family=='missing_nested' else ('step',),'head'))
    if family=='observed_consistent':add('direct1','head',b,'s1');add('direct2','head',b,'s2');add('path','step',b,'s3')
    elif family=='observed_competing':add('direct','head',b,'s1');add('path','step',c,'s2')
    elif family=='observed_conflict':add('direct1','head',b,'s1');add('direct2','head',c,'s2');add('path','step',b,'s3')
    elif family=='missing_flat':add('path','step',b,'s1')
    elif family=='missing_nested':laws.append(h.Law('sub',('leaf',),'dep'));add('path','leaf',b,'s1')
    elif family=='missing_conflict':laws.append(h.Law('other',('other',),'head'));add('path1','step',b,'s1');add('path2','other',c,'s2')
    elif family=='truncated':
        for i in range(300):add(f'direct{i:03d}','head',b,f's{i:03d}')
        add('path','step',c,'alt')
    for i in range(junk):
        name=f'junk{i:03d}';roles.append(h.Role(name,'T','T',False));laws.append(h.Law(name,('step',),name))
    w=h.Map(entities,tuple(roles),tuple(facts));return dict(name=f'generated/{seed}/{junk}/{family}',aliases=[],world=w,laws=tuple(laws),scope='C',subject='a',head='head',panel='generated',family=family,junk=junk,seed=seed)

def independent_observation(w,q,scope):
    # Independent external full immutable fixture enumeration only for oracle,
    # not part of any measured runtime probe. Current role typed and row IDs.
    role=w.schema.get(q.predicate)
    if role is None or role.functional is not True or w.entities.get(q.subject)!=role.domain or not w.scope_versions.get(scope):return 'unsupported',(),()
    rows=tuple(sorted((f for f in w.facts if f.scope==scope and f.subject==q.subject and f.role==q.predicate),key=lambda f:f.key));values=tuple(sorted({f.obj for f in rows}))
    return ('missing' if not rows else 'observed' if len(values)==1 else 'conflict'),values,rows

def validate(r,w,p,q,obs,values,rows):
    assert r.work<=r.budget and not r.execution_permitted and not r.write_permitted
    assert (r.owner,r.generation,r.context,r.scope_version)==(p.owner,p.generation,p.context,p.scope_version)
    if r.observation is not None:
        v=r.observation;assert v.complete_observation_slot and not v.laws_evaluated and not v.conditional_closure_qualified
        assert (v.owner,v.generation,v.context,v.scope_version,v.query)==(p.owner,p.generation,p.context,p.scope_version,q)
        assert v.status==obs and tuple(e.id for e in v.observations)==tuple(x.key for x in rows)
        assert tuple((e.id,e.subject,e.predicate,e.object,e.source,e.context,e.version,e.scope_version) for e in v.observations)==tuple((x.key,x.subject,x.role,x.obj,x.source,x.scope,p.generation,p.scope_version) for x in rows)
    if r.status=='observed_sufficient':assert obs=='observed' and r.values==((values[0],'observed'),) and not r.conditional_attempted and not r.conditional_qualified
    elif r.status=='observed_conflict':assert obs=='conflict' and r.observation is not None and not r.values and not r.conditional_attempted
    elif r.conditional_attempted:assert obs=='missing' and r.observation is not None and not r.observation.observations
    if r.conditional_qualified:assert r.conditional is not None and r.conditional.primary_qualified and r.values==r.conditional.values
    if obs!='missing':assert not r.conditional_attempted
    if not r.conditional_qualified:assert r.conditional is None
    if r.status=='unqualified':assert not r.values

def main():
    reference=Path(os.environ['GOA_U16_REFERENCE']);h,binding,mod=load_author(reference);cases=author_cases(mod)+[generated(h,seed,junk,f) for seed in SEEDS for junk in JUNK_COUNTS for f in FAMILIES];rows=[]
    for case_index,c in enumerate(cases):
        w=c['world'];laws=c['laws'];q=Query(c['subject'],c['head']);pin,pin_work=caller_catalog_pin(binding,w,laws,owner=OWNER,context=c['scope']);task=ObservedSufficientTask(pin,laws,q,OBJECTIVE);obs,vals,refs=independent_observation(w,q,c['scope']);full_task=LogicalTask(pin,laws,q)
        reference_full=orchestrate_reused(binding,w,full_task,budget=10**6)
        for cap in CAPS:
            static=orchestrate_reused(binding,w,full_task,budget=cap)
            rows.append(dict(case_index=case_index,generation=w.version,scope=c['scope'],subject=c['subject'],head=c['head'],name=c['name'],aliases=c['aliases'],panel=c['panel'],family=c['family'],junk=c['junk'],seed=c['seed'],cap=cap,mode='cold_complete',obs=obs,observed_count=len(refs),laws=len(laws),pin_work=pin_work,work=static.work,status=static.status,reason=static.reason,values=static.values,qualified=static.primary_qualified,conditional_attempted=True,conditional_qualified=static.primary_qualified,complete_reference_status=reference_full.status,complete_reference_values=reference_full.values))
            for mode in MODES:
                r=read_observed_sufficient(binding,w,task,owner=OWNER,budget=cap,mode=mode);validate(r,w,pin,q,obs,vals,refs)
                if r.conditional_qualified and reference_full.primary_qualified:assert (r.conditional.status,r.values)==(reference_full.status,reference_full.values)
                if cap==CAPS[-1] and obs=='observed' and len(refs)<=256:assert r.status=='observed_sufficient',(c['name'],mode,r.reason)
                if cap==CAPS[-1] and obs=='conflict' and len(refs)<=256:assert r.status=='observed_conflict',(c['name'],mode,r.reason)
                if cap==CAPS[-1] and obs=='missing' and reference_full.primary_qualified:assert r.conditional_qualified,(c['name'],mode,r.reason)
                rows.append(dict(case_index=case_index,generation=w.version,scope=c['scope'],subject=c['subject'],head=c['head'],name=c['name'],aliases=c['aliases'],panel=c['panel'],family=c['family'],junk=c['junk'],seed=c['seed'],cap=cap,mode=mode,obs=obs,observed_count=len(refs),laws=len(laws),pin_work=pin_work,work=r.work,status=r.status,reason=r.reason,values=r.values,qualified=r.status!='unqualified',conditional_attempted=r.conditional_attempted,conditional_qualified=r.conditional_qualified,complete_reference_status=reference_full.status,complete_reference_values=reference_full.values,preflight=r.preflight_work,probe=r.probe_work,verification=r.verification_work,output=r.output_work,conditional=r.conditional_work))
        print(c['panel'],c['name'],obs,reference_full.status,flush=True)
    Path(__file__).with_name('OBSERVED_SUFFICIENT_BENCHMARK.json').write_text(json.dumps(rows,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':main()
