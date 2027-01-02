"""Fresh-process exact result/exception parity against pinned GY21 facade.
No raw upstream source published; uses authorized reference fixture plus
actual synthetic current HKB Maps. Canonical full nested public results.
"""
import os,sys,json,subprocess
from pathlib import Path
from dataclasses import fields,is_dataclass,replace
from collections.abc import Mapping
from enum import Enum
from hashlib import sha256
HERE=Path(__file__).parent
BASE=Path(os.environ['GOA_STRICT_BASE']);FAST=Path(os.environ['GOA_STRICT_FAST'])
REF=Path(os.environ['GOA_U16_REFERENCE'])
def canon(x):
    if x is None or type(x) in (str,int,float,bool):return x
    if isinstance(x,Enum):return ('enum',type(x).__module__,type(x).__qualname__,canon(x.value))
    if is_dataclass(x) and not isinstance(x,type):return ('dataclass',type(x).__module__,type(x).__qualname__,tuple((f.name,canon(getattr(x,f.name))) for f in fields(x)))
    if isinstance(x,Mapping):return ('mapping',tuple(sorted(((canon(k),canon(v)) for k,v in x.items()),key=lambda z:repr(z[0]))))
    if type(x) in (tuple,list):return (type(x).__name__,tuple(canon(v) for v in x))
    if type(x) in (set,frozenset):return (type(x).__name__,tuple(sorted(map(canon,x),key=repr)))
    raise TypeError('unsupported result field '+type(x).__qualname__)
def load(snap):
    sys.path.insert(0,str(snap));sys.path.insert(0,str(REF))
    import hkb
    from goa_yellow.hkb_direct import bind_hkb_read
    bundle=json.loads((REF/'examples/chess.json').read_text());w=hkb.Map.load(bundle['map']);laws=tuple(hkb.Law.load(x) for x in bundle['laws']);b=bind_hkb_read(hkb.read)
    return hkb,w,laws,b

def child(which):
    h,w,laws,b=load(BASE if which=='baseline' else FAST)
    from goa_yellow import fast_menu as m
    from goa_yellow.path_read import read_path
    from goa_yellow.proofs import Query
    results=[]
    def record(label,world,intent,**kwargs):
        try:
            r=m.dispatch(world,intent,**kwargs)
            assert not r.execution_permitted and r.charged<=kwargs['budget']
            if r.result is not None and type(intent.laws) is tuple and not intent.laws:
                d=read_path(world,owner=intent.owner,context=intent.context,query=intent.query,laws=(),budget=r.effective_budget,audit_laws=intent.audit_laws,independent_plan=True)
                assert r.result==d and r.charged==d.work_units
            results.append((label,canon(r),r.charged))
        except (ValueError,TypeError,AttributeError,KeyError) as e:
            results.append((label,'exception',type(e).__module__,type(e).__qualname__,str(e)))
    # Exact original U16 authored current Map + original conflict revision.
    conflict=w.revise(add=[replace(w.records['B3'],key='bad',obj='медь')])
    cases=[('scope-'+scope,w,scope,Query('конь',laws[0].head)) for scope in ('А','Б','В','Г','missing')]
    cases += [('conflict',conflict,'Б',Query('конь',laws[0].head)),('filter_present',w,'Б',Query('конь',laws[0].head,'дерево')),('filter_different',w,'Б',Query('конь',laws[0].head,'медь')),('bad_subject',w,'Б',Query('missing',laws[0].head)),('bad_role',w,'Б',Query('конь','missing')),('bad_object',w,'Б',Query('конь',laws[0].head,'missing'))]
    # Actual typed set-valued multiple rows, same endpoint multiple source
    # receipts, high cardinality and open missing. No synthetic authority.
    entities={'s':'T',**{f'v{j}':'T' for j in range(40)}}
    roles=(h.Role('r','T','T',False),h.Role('f','T','T',True))
    facts=tuple(h.Fact(f'k{j:02d}','C','s','r',f'v{j}','g'+str(j%3)) for j in range(40))
    for n in (0,1,2,20,40):
        ww=h.Map(entities,roles,(*facts[:n],h.Fact('fg','C','v0','f','v1','other')))
        cases.append(('set'+str(n),ww,'C',Query('s','r')))
    dd=h.Map(entities,roles,(h.Fact('u','C','s','r','v0','one'),h.Fact('v','C','s','r','v0','two'),h.Fact('z','C','s','r','v1','three')))
    cases.append(('duplicate_source',dd,'C',Query('s','r')))
    for name,world,scope,q in cases:
        for audit in (False,True):
            i=m.RelationIntent('owner',world.version,scope,q,(),audit_laws=audit)
            for cap in (0,1,2,8,9,10,16,32,64,90,92,128,1024,100000):
                for tag,hint in (('none',None),('valid',m.ResourceHint('owner',world.version,128,64)),('full',m.ResourceHint('owner',world.version,256,0)),('zero',m.ResourceHint('owner',world.version,0,0))):
                    record((name,audit,cap,tag),world,i,budget=cap,hkb_binding=b,resources=hint)
            for tag,binding in (('none',None),('forged',replace(b)),('object',object())):
                record((name,audit,'binding',tag),world,i,budget=100000,hkb_binding=binding)
            for tag,hint in (('owner',m.ResourceHint('foreign',world.version,256,0)),('stale',m.ResourceHint('owner','stale',256,0)),('q8',m.ResourceHint('owner',world.version,257,0)),('bool',m.ResourceHint('owner',world.version,True,0)),('object',object())):
                record((name,audit,'hint',tag),world,i,budget=100000,hkb_binding=b,resources=hint)
            record((name,audit,'stale'),world,replace(i,generation='stale'),budget=100000,hkb_binding=b)
            record((name,audit,'nav'),world,i,budget=100000,hkb_binding=b,navigation=object())
            for tag,opts in (('badbudget',dict(budget=-1)),('boolbudget',dict(budget=True)),('badaudit',dict(budget=100,audit_mode='bad')),('badbuild',dict(budget=100,build_mode='bad')),('legacy',dict(budget=100,audit_mode='legacy_shape',build_mode='legacy_shape')),('selected',dict(budget=100,build_mode='selected'))):
                record((name,audit,tag),world,i,hkb_binding=b,**opts)
    # Exact existing fallback for nonempty/invalid law menu; keep legacy API.
    for lawset in ([],laws):
        i=m.RelationIntent('owner',w.version,'Б',Query('конь',laws[0].head),lawset,audit_laws=True)
        for cap in (0,64,1024):record(('fallback',str(type(lawset)),cap),w,i,budget=cap,hkb_binding=b)
    return results

if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(child(sys.argv[-1]),ensure_ascii=False))
    else:
        script=str(Path(__file__).resolve())
        a=json.loads(subprocess.run([sys.executable,script,'--child','baseline'],check=True,capture_output=True,text=True).stdout)
        b=json.loads(subprocess.run([sys.executable,script,'--child','modified'],check=True,capture_output=True,text=True).stdout)
        assert a==b,next(((x,y) for x,y in zip(a,b) if x!=y),None)
        counts={}
        for r in a:
            key='exception' if r[1]=='exception' else dict(r[1][3])['status'];counts[key]=counts.get(key,0)+1
        raw=json.dumps(a,separators=(',',':'),ensure_ascii=False).encode()
        out={'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'cases':len(a),'exact_result_exception_parity':len(a),'status_counts':counts,'canonical_sha256':sha256(raw).hexdigest()}
        Path(os.environ.get('GOA_STRICT_RESULT',str(HERE/'STRICT_FAST_PARITY.json'))).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(out)
