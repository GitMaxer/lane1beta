"""Fresh minimal source-only profile for explicit v1 and compact v2 outline.

Current proof package snapshot + exact optional overlay, external pinned HKB
core only. Discover actual cold and exercised module inventory, then
reproduce on exact minimal copied production-source filenames only.
"""
import argparse,hashlib,json,subprocess,sys,tempfile
from pathlib import Path
PREFIX=Path('experiments/knowledge_core_unification/goa_yellow')
OLD='baa3063bbd5c10e136229ea8ec0dc0aa15dbf5e8856a9e1ca29bc2fbd13044e1'
NEW='bae7d5d1d25cc0e1c67214689c0a4da591d4f9df9fc068494a20b53b918f3cd8'
COMPACT='fd4bde1415023d2b056e984b6cd18b9dcc6833ef28d4fb3503f75a4996d6ce96'
CORE='68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998'
def sha(b):return hashlib.sha256(b).hexdigest()
CHILD=r'''
import sys,importlib,importlib.util,json,hashlib
from pathlib import Path
root,corepath,mode,out=sys.argv[1:]
assert sys.flags.isolated==1
sys.path.insert(0,root)
pkg='experiments.knowledge_core_unification.goa_yellow'
def sha(b):return hashlib.sha256(b).hexdigest()
def load(n):return importlib.import_module(pkg+'.'+n)
def inv():
    rows=[]
    for n,m in tuple(sys.modules.items()):
        if n==pkg or n.startswith(pkg+'.'):
            f=Path(m.__file__);assert f.resolve().is_relative_to(Path(root).resolve()),(n,f)
            raw=f.read_bytes();rows.append(dict(module=n,path=str(f.relative_to(Path(root))),bytes=len(raw),sha256=sha(raw)))
    return sorted(rows,key=lambda x:x['module'])
O=load('compact_transitive_outline' if mode=='compact' else 'transitive_witness_outline')
cold=inv()
if mode!='compact':assert pkg+'.compact_transitive_outline' not in sys.modules
P=Path(corepath);assert sha(P.read_bytes())=='68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998'
spec=importlib.util.spec_from_file_location('goa_profile_exact_hkb_core',P)
h=importlib.util.module_from_spec(spec);sys.modules[spec.name]=h;spec.loader.exec_module(h)
b=load('hkb_direct').bind_hkb_read(h.read);R=load('recursive_reasoning');C=load('law_catalog');T=load('transitive_copy_scc');Q=load('proofs').Query
roles=tuple(h.Role(p,'T','T',False)for p in ('h0','h1','edge'))
world=h.Map({x:'T'for x in ('a','b','c','d')},roles,tuple(h.Fact(f'f{i}','scope',s,'edge',t,f'group{i%2}')for i,(s,t)in enumerate((('a','b'),('b','c'),('c','d')))))
laws=(h.Law('copy0',('h1',),'h0'),h.Law('copy1',('h0',),'h1'),h.Law('binary',('h1','h1'),'h0'),h.Law('terminal',('edge',),'h1'))
q=Q('a','h0');pin,_=C.caller_catalog_pin(b,world,laws,owner='profile-owner',context='scope')
rb=R.RecursiveBudget(max_work_units=1000000,max_values=2048,max_rank=128)
a=T.certified_transitive_scc_read(b,world,pin,q,laws,total_work_units=1000000,budget=rb)
assert a.complete,a.reason
cue=load('goa_native').cue_bytes((1.,-0.)+(0.,)*62)
kw=dict(expected_world=world,selected_object='d',input64=cue,total_work_units=1000000,budget=rb)
if mode=='compact':
    z=O.build_compact_outline(b,world,pin,q,laws,a.result,**kw);assert z.outline is not None,z.reason
    v=O.verify_compact_outline(b,world,pin,q,laws,a.result,z.outline,**kw)
    d=O.decode_compact_outline(z.outline.wire,total_work_units=1000000)
    assert d.ok,d.reason;raw=json.dumps(d.semantic_payload,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    semantic=sha(raw);semantic_bytes=len(raw)
else:
    z=O.build_transitive_outline(b,world,pin,q,laws,a.result,**kw);assert z.outline is not None,z.reason
    v=O.verify_transitive_outline(b,world,pin,q,laws,a.result,z.outline,**kw)
    semantic=z.outline.seal;semantic_bytes=z.outline.sealed_payload_bytes
assert v.ok and not v.execution_permitted and not z.outline.execution_permitted and not z.outline.source_authenticated
assert not any(n.startswith(('ziwago','torch','numpy'))for n in sys.modules)
if mode!='compact':assert pkg+'.compact_transitive_outline' not in sys.modules
data=dict(mode=mode,cold=cold,exercised=inv(),semantic_sha256=semantic,semantic_bytes=semantic_bytes,transport_bytes=z.outline.sealed_payload_bytes,
         build_work=z.work,verify_work=v.work,closure_read_work=a.work,native_imports=False,execution_permitted=False)
Path(out).write_text(json.dumps(data,indent=2)+'\n')
'''
def write(root,files):
    p=root/PREFIX;p.mkdir(parents=True,exist_ok=True)
    for k,v in files.items():(p/k).write_bytes(v)
def run(root,core,mode,out):
    subprocess.run([sys.executable,'-I','-B','-c',CHILD,str(root),str(core),mode,str(out)],cwd=root,check=True)
    return json.loads(out.read_bytes())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package-source',type=Path,required=True)
    p.add_argument('--compact-dir',type=Path,default=Path(__file__).parent)
    p.add_argument('--core',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();d=a.compact_dir.resolve();core=a.core.resolve();assert sha(core.read_bytes())==CORE
    old=(d/'transitive_witness_outline_v1_frozen.py').read_bytes();new=(d/'transitive_witness_outline.py').read_bytes();compact=(d/'compact_transitive_outline.py').read_bytes()
    assert (sha(old),sha(new),sha(compact))==(OLD,NEW,COMPACT)
    source={x.name:x.read_bytes()for x in a.package_source.resolve().glob('*.py')}
    rows=[]
    with tempfile.TemporaryDirectory(prefix='outline-profile-')as tmp:
        base=Path(tmp)
        for mode in ('v1-old','v1-new','compact'):
            files=dict(source);files['transitive_witness_outline.py']=old if mode=='v1-old' else new
            if mode=='compact':files['compact_transitive_outline.py']=compact
            else:files.pop('compact_transitive_outline.py',None)
            full=base/(mode+'-discover');minimal=base/(mode+'-minimal');write(full,files)
            out=base/'result.json';r=run(full,core,mode,out)
            names={Path(x['path']).name for x in r['exercised']}
            write(minimal,{n:files[n]for n in names})
            z=run(minimal,core,mode,out);assert r==z,(mode,r,z)
            r['exact_minimal_reproduced']=True;r['cold_count']=len(r['cold']);r['exercised_count']=len(r['exercised'])
            r['cold_source_bytes']=sum(x['bytes']for x in r['cold']);r['exercised_source_bytes']=sum(x['bytes']for x in r['exercised'])
            rows.append(r)
        assert len({(r['semantic_sha256'],r['semantic_bytes'])for r in rows})==1
        assert rows[0]['build_work']==rows[1]['build_work'] and rows[0]['verify_work']==rows[1]['verify_work']
    a.output.write_text(json.dumps(dict(core_sha256=CORE,profiles=rows),indent=2)+'\n')
if __name__=='__main__':main()
