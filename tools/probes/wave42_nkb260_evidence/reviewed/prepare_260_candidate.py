"""Local-only provisional source diagnostic, never production admission."""
from pathlib import Path
import hashlib, ast, json, shutil, sys
p=Path(__file__).resolve().parent; old=p/'hmt12-candidate'; cur=p.parent/'ci-shared-sparse'; dest=p/'nkb260-candidate'
sys.path.insert(0,str(cur))
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from tools.probes import prepare_wave42_source_qualification as prior
OLD='c552b51f72cddeea9dc138a78330bb80e9d08592b31a163bc1280a269c83d743'; NEW='962bc6c956a7f72d25c665b2229df1174fdc519860b8e6269ba96ea76beb2029'
assert runtime_package_sha256(old)==(OLD,255) and runtime_package_sha256(cur)==(NEW,260)
def sha(s): return hashlib.sha256(s).hexdigest()
def inv(root): return {str(x.relative_to(root/'ziwago')):sha(x.read_bytes()) for x in (root/'ziwago').rglob('*.py')}
a=inv(old);b=inv(cur); changed={k:{'old':a.get(k),'new':b.get(k)} for k in sorted(a.keys()|b.keys()) if a.get(k)!=b.get(k)}
assert set(changed)=={'cortex/moe_cortex.py','organism/flat.py','memory/native_knowledge_core.py','memory/native_knowledge_coordinates.py','memory/native_knowledge_port.py','memory/native_role_resonance.py','memory/native_geometric_cognition.py'}
def get(path,root): return ast.parse((root/'ziwago'/path).read_text())
def same(x,y): assert ast.dump(x,include_attributes=False)==ast.dump(y,include_attributes=False)
path='cortex/moe_cortex.py';o=get(path,old);n=get(path,cur)
imports=[x for x in n.body if isinstance(x,ast.ImportFrom) and x.module=='memory.native_knowledge_port'];assert len(imports)==1;n.body.remove(imports[0]);assert ast.unparse(imports[0])=='from ..memory.native_knowledge_port import local_afferent as _native_knowledge_afferent'
args=[x for x in ast.walk(n) if isinstance(x,ast.keyword) and x.arg=='x_ff' and ast.unparse(x.value)=='_native_knowledge_afferent(self, cid, x_in, self.global_clock_tick)'];assert len(args)==1;args[0].value=ast.Name(id='x_in',ctx=ast.Load());same(o,n)
path='organism/flat.py';o=get(path,old);n=get(path,cur)
imports=[x for x in n.body if isinstance(x,ast.ImportFrom) and x.module=='ziwago.memory.native_knowledge_port'];assert len(imports)==1;n.body.remove(imports[0]);assert ast.unparse(imports[0])=='from ziwago.memory.native_knowledge_port import knowledge_window as _native_knowledge_window'
x=[(c,m) for c in ast.walk(n) if isinstance(c,ast.ClassDef) for m in c.body if isinstance(m,ast.FunctionDef) and m.name=='native_knowledge_session'];assert len(x)==1;x[0][0].body.remove(x[0][1]);
ws=[w for w in ast.walk(n) if isinstance(w,ast.With) and any(ast.unparse(it.context_expr)=='_native_knowledge_window(self, q_vec, pos)' for it in w.items)];assert len(ws)==1;w=ws[0];assert len(w.items)==2 and ast.unparse(w.items[0].context_expr)=='credit_scope' and ast.unparse(w.items[1].optional_vars)=='knowledge';w.items.pop();assert ast.unparse(w.body[-1])=='if knowledge is not None:\n    knowledge.finish(out)';w.body.pop();same(o,n)
# Preserve original production guards; generate separate candidate consumer tree with exact local pins.
assert not dest.exists();shutil.copytree(old,dest,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache'))
shutil.rmtree(dest/'ziwago');shutil.copytree(cur/'ziwago',dest/'ziwago',ignore=shutil.ignore_patterns('__pycache__'))
old_ns='zano_research_hmt12_candidate';new_ns='zano_research_nkb260_audit_candidate';base=dest/'tools/probes';(base/old_ns).rename(base/new_ns)
f=base/new_ns/'__init__.py';s=f.read_text();assert s.count(OLD)==1 and s.count(',255)')==1;f.write_text(s.replace(OLD,NEW).replace(',255)',',260)').replace('current HMT12','current NKB260 audit'))
f=base/new_ns/'native_factorized_dynamics.py';s=f.read_text();assert s.count(a['cortex/moe_cortex.py'])==1;f.write_text(s.replace(a['cortex/moe_cortex.py'],b['cortex/moe_cortex.py']))
manifest=json.loads((p/'hmt12-current/experiments/knowledge_core_unification/purple_hmt_native_qualification_p367/HMT12_SOURCE_REVIEW.json').read_text());
for name in manifest['pin_replacements']:
 f=dest/name;s=f.read_text();assert s.count(OLD)==1;f.write_text(s.replace(OLD,NEW))
for f in (dest/'tests').glob('test_zano_*.py'):
 s=f.read_text();f.write_text(s.replace(old_ns,new_ns))
receipt={'scope':'unapproved local NKB260 source candidate only; non-production','historical_hmt12_runtime':OLD,'current_runtime':NEW,'source_delta':changed,'ast_check':'exact default path after specified import/opt-in wrapper subtraction; no native files rewritten','generated_namespace':new_ns,'source_module_hashes':{f.name:sha(f.read_bytes()) for f in (base/new_ns).iterdir() if f.is_file()}}
(dest/'LOCAL_NKB260_CANDIDATE.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n');print('exact 260 candidate prepared, old gates unchanged')
