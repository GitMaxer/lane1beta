"""Independent isolated, provenance-pinned NKB3 consumer qualification candidate.
Historical guards and source files stay untouched. Generate a new candidate
checkout from thirty-one exact source deltas and exact reviewed consumer bytes, then
run current native tests. This is not a production qualification or approval;
old CI remains fail-closed until evidence is independently reviewed.
"""
import argparse,ast,hashlib,json,shutil
from pathlib import Path
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from tools.probes import prepare_wave42_source_qualification as prior

def sha(raw):return hashlib.sha256(raw).hexdigest()
def read(path,expected):
 if path.is_symlink()or not path.is_file():raise ValueError(f'not a reviewed regular source: {path.name}')
 b=path.read_bytes()
 if sha(b)!=expected:raise ValueError(f'changed reviewed input: {path.name}')
 return b
REVIEW_MANIFEST_SHA256='0501078110c4b405ecb3522ccad7ff07c8a23e0668d6216f7f7132ea9c60f178'
def reviewed_manifest():
 manifest=json.loads(read(Path(__file__).with_name('NKB3_SOURCE_REVIEW.json'),REVIEW_MANIFEST_SHA256))
 base=json.loads(read(Path(__file__).with_name('HMT12_SOURCE_REVIEW.json'),manifest['hmt12_manifest_sha256']))
 for key in ('consumer_files','mesh_files','helpers','pin_replacements','historical_commit','historical_runtime'):
  if manifest[key]!=base[key]:raise ValueError('legacy HMT12 review input changed')
 for path,prior_delta in base['changed_source'].items():
  if manifest['changed_source'].get(path)!=prior_delta:raise ValueError('legacy HMT12 source delta changed')
 if set(manifest['changed_source'])!=set(base['changed_source'])|set(manifest['additive_from_hmt12']):raise ValueError('unexpected NKB3-only source inventory')
 for path,d in manifest['additive_from_hmt12'].items():
  if manifest['changed_source'][path]!=d:raise ValueError('unexpected NKB3 source delta')
 return manifest
def native_inventory(root):
 native=root/'ziwago';paths=list(native.rglob('*.py'))
 if native.is_symlink() or any(p.is_symlink() or not p.is_file() for p in paths):raise ValueError('nonregular native source')
 return {p.relative_to(native).as_posix():sha(p.read_bytes()) for p in paths}
def main():
 p=argparse.ArgumentParser();p.add_argument('--historical',type=Path,required=True);p.add_argument('--current',type=Path,required=True);p.add_argument('--consumers',type=Path,required=True);p.add_argument('--dest',type=Path,required=True);q=p.parse_args();manifest=reviewed_manifest();old=manifest['historical_runtime'];new=manifest['current_runtime']
 if sha(Path(prior.__file__).read_bytes())!=manifest['helpers']['tools/probes/prepare_wave42_source_qualification.py']:raise ValueError('unreviewed imported qualification helper')
 if runtime_package_sha256(q.historical)!=(old,233) or runtime_package_sha256(q.current)!=(new,260):raise ValueError('unreviewed exact runtime package')
 a=native_inventory(q.historical);b=native_inventory(q.current);delta={k:{'old':a.get(k),'new':b.get(k)}for k in sorted(a.keys()|b.keys())if a.get(k)!=b.get(k)}
 if delta!=manifest['changed_source']:raise ValueError('unreviewed source delta')
 # Review default existing encoder implementation structurally: exactly one
 # appended optional method, no alteration of any prior method or statement.
 old_ast=ast.parse((q.historical/'ziwago/core/sdr.py').read_text());new_ast=ast.parse((q.current/'ziwago/core/sdr.py').read_text());matches=[]
 for cls in new_ast.body:
  if isinstance(cls,ast.ClassDef):
   for node in list(cls.body):
    if isinstance(node,ast.FunctionDef)and node.name=='compile_harmonic_microzones':matches.append(node);cls.body.remove(node)
 if len(matches)!=1 or ast.dump(old_ast,include_attributes=False)!=ast.dump(new_ast,include_attributes=False):raise ValueError('legacy native SDR path changed')
 # Compare the physically exercised default present path structurally. Only
 # the appended optional keyword, null schedule handling, alternate tick tensor
 # and conditional receipt are removed by this exact known AST normalization.
 # Entire native package and delta pins above still bind the removed branches.
 path='ziwago/organism/integrated.py'
 old_integrated=ast.parse((q.historical/path).read_text());new_integrated=ast.parse((q.current/path).read_text())
 m=next(n for c in new_integrated.body if isinstance(c,ast.ClassDef) and c.name=='IntegratedOrganism' for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='present')
 if m.args.args[-1].arg!='fixed_tick_inputs' or ast.unparse(m.args.defaults[-1])!='None':raise ValueError('unexpected default schedule keyword')
 m.args.args.pop();m.args.defaults.pop()
 if [ast.unparse(i).splitlines()[0] for i in m.body[20:23]]!=['scheduled = None','sent_inputs = None','if fixed_tick_inputs is not None:']:raise ValueError('unexpected schedule initialization')
 del m.body[20:23]
 loop=next(n for n in ast.walk(m) if isinstance(n,ast.For) and ast.unparse(n.target)=='tick_index')
 if ast.unparse(loop.body[0])!='tick_input = x if scheduled is None else scheduled[tick_index]' or ast.unparse(loop.body[1]).splitlines()[0]!='if sent_inputs is not None:':raise ValueError('unexpected schedule dispatch')
 del loop.body[:2]
 call=loop.body[0].value
 if not isinstance(call,ast.Call) or ast.unparse(call.func)!='self.tick' or ast.unparse(call.args[1])!='tick_input':raise ValueError('unexpected default tick input')
 call.args[1]=ast.Name(id='x',ctx=ast.Load())
 if ast.unparse(m.body[30]).splitlines()[0]!='if sent_inputs is not None:':raise ValueError('unexpected schedule receipt')
 del m.body[30]
 if ast.dump(old_integrated,include_attributes=False)!=ast.dump(new_integrated,include_attributes=False):raise ValueError('legacy native integrated.present path changed')
 # Both new transport call sites must be the known opt-in no-session form.
 port=ast.parse((q.current/'ziwago/memory/native_knowledge_port.py').read_text())
 pfunc={n.name:n for n in port.body if isinstance(n,ast.FunctionDef)}
 if ast.unparse(pfunc['local_afferent']) != 'def local_afferent(cortex, z, x, tick):\n    w = _WINDOW.get()\n    return x if w is None or w.cortex is not cortex else w.afferent(z, x, tick)':raise ValueError('legacy afferent no-session boundary changed')
 if ast.unparse(pfunc['knowledge_window'].body[1]) != 'if s is None or s.owner is not owner:\n    yield None\n    return':raise ValueError('legacy decode no-session boundary changed')
 for key in ('_SESSION','_WINDOW'):
  var=next(n for n in port.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id==key)
  if not isinstance(var.value,ast.Call) or ast.unparse(var.value.func)!='ContextVar' or len(var.value.keywords)!=1 or var.value.keywords[0].arg!='default' or not isinstance(var.value.keywords[0].value,ast.Constant) or var.value.keywords[0].value.value is not None:raise ValueError('non-null default new transport state')
 path='ziwago/cortex/moe_cortex.py'
 old_moe=ast.parse((q.historical/path).read_text());new_moe=ast.parse((q.current/path).read_text())
 imp=[n for n in new_moe.body if isinstance(n,ast.ImportFrom) and ast.unparse(n)=='from ..memory.native_knowledge_port import local_afferent as _native_knowledge_afferent']
 if len(imp)!=1:raise ValueError('unexpected transport import')
 new_moe.body.remove(imp[0]);kw=[n for n in ast.walk(new_moe) if isinstance(n,ast.keyword) and n.arg=='x_ff' and ast.unparse(n.value)=='_native_knowledge_afferent(self, cid, x_in, self.global_clock_tick)']
 if len(kw)!=1:raise ValueError('unexpected transport afferent call')
 kw[0].value=ast.Name(id='x_in',ctx=ast.Load())
 if ast.dump(old_moe,include_attributes=False)!=ast.dump(new_moe,include_attributes=False):raise ValueError('legacy MoE AST changed')
 path='ziwago/organism/flat.py'
 old_flat=ast.parse((q.historical/path).read_text());new_flat=ast.parse((q.current/path).read_text())
 imp=[n for n in new_flat.body if isinstance(n,ast.ImportFrom) and ast.unparse(n)=='from ziwago.memory.native_knowledge_port import knowledge_window as _native_knowledge_window']
 if len(imp)!=1:raise ValueError('unexpected decode transport import')
 new_flat.body.remove(imp[0]);methods=[]
 for cls in new_flat.body:
  if isinstance(cls,ast.ClassDef):
   for node in list(cls.body):
    if isinstance(node,ast.FunctionDef) and node.name=='native_knowledge_session':methods.append(node);cls.body.remove(node)
 if len(methods)!=1:raise ValueError('unexpected session method')
 windows=[n for n in ast.walk(new_flat) if isinstance(n,ast.With) and len(n.items)==2 and ast.unparse(n.items[0].context_expr)=='credit_scope' and ast.unparse(n.items[1].context_expr)=='_native_knowledge_window(self, q_vec, pos)']
 if len(windows)!=1 or len(windows[0].body)!=2 or ast.unparse(windows[0].body[1])!='if knowledge is not None:\n    knowledge.finish(out)':raise ValueError('unexpected decode transport scope')
 windows[0].items.pop();windows[0].body.pop()
 if ast.dump(old_flat,include_attributes=False)!=ast.dump(new_flat,include_attributes=False):raise ValueError('legacy Flat AST changed')
 if q.dest.exists():raise ValueError('fresh isolated candidate destination required')
 # Read and verify all reviewed consumer bytes before any write.
 payload={}
 for family in ('consumer_files','mesh_files','helpers'):
  for path,digest in manifest[family].items():payload[path]=read(q.consumers/path,digest)
 for path in manifest['pin_replacements']:
  raw=payload[path];marker=old.encode()
  if raw.count(marker)!=1:raise ValueError('exact reviewed runtime marker required')
  payload[path]=raw.replace(marker,new.encode())
 # Generate separate current Mesh audit namespace. Preserve original modules.
 mesh_prefix='tools/probes/zano_research/';candidate_prefix='tools/probes/zano_research_nkb3_candidate/'
 for name,old_sha,_ in prior.MODULES:
  raw=payload[mesh_prefix+name]
  if sha(raw)!=old_sha:raise ValueError('unreviewed exact Mesh consumer input')
  if name=='native_factorized_dynamics.py':
   marker=prior.LEGACY_SOURCE_SHA256.encode();source=b['cortex/moe_cortex.py'].encode()
   if raw.count(marker)!=1:raise ValueError('legacy Mesh guard marker')
   raw=raw.replace(marker,source)
  if name=='__init__.py':
   helper=manifest['helpers']['tools/probes/prepare_wave42_source_qualification.py']
   raw+=f'''\n# Explicit current-source candidate guard, no historical namespace override.\nimport hashlib as _hashlib\nfrom pathlib import Path as _Path\nfrom tools.probes import prepare_wave42_source_qualification as _setup\nimport ziwago as _ziwago\n_root=_Path(__file__).resolve().parents[3]\n_helper=_Path(_setup.__file__).resolve()\nif (_helper!=_root/'tools/probes/prepare_wave42_source_qualification.py' or _hashlib.sha256(_helper.read_bytes()).hexdigest()!='{helper}' or _Path(_ziwago.__file__).resolve().parent!=_root/'ziwago' or _setup.runtime_package_sha256(_root)!=('{new}',260)):\n    raise ValueError('unreviewed current NKB3 native package/consumer bytes')\ndel _hashlib,_Path,_setup,_ziwago,_root,_helper\n'''.encode()
  payload[candidate_prefix+name]=raw
 # Standalone destination only. No modification of original checkout/guards.
 q.dest.mkdir(parents=True);shutil.copytree(q.current/'ziwago',q.dest/'ziwago',ignore=shutil.ignore_patterns('__pycache__'))
 for path,raw in payload.items():f=q.dest/path;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(raw)
 receipt=dict(scope='unapproved detached current NKB3 candidate',runtime=new,source_delta=delta,output_files={path:sha(raw)for path,raw in payload.items()})
 (q.dest/'CANDIDATE_MANIFEST.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n');print('generated exact current NKB3 candidate; run fresh qualification, no CI admission')
if __name__=='__main__':main()
