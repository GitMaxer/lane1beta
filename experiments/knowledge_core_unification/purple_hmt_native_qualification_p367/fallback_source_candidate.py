"""P390: isolated, provenance-pinned HMT3 + P262 candidate qualification.
Historical guards and source files stay untouched. Generate a new candidate
checkout from five exact source deltas and exact reviewed consumer bytes, then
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
def native_inventory(root):return {p.relative_to(root/'ziwago').as_posix():sha(p.read_bytes())for p in (root/'ziwago').rglob('*.py')}
def main():
 p=argparse.ArgumentParser();p.add_argument('--historical',type=Path,required=True);p.add_argument('--current',type=Path,required=True);p.add_argument('--consumers',type=Path,required=True);p.add_argument('--dest',type=Path,required=True);q=p.parse_args();manifest=json.loads(Path(__file__).with_name('CURRENT_FALLBACK_REVIEW.json').read_text());old=manifest['historical_runtime'];new=manifest['current_runtime']
 if sha(Path(prior.__file__).read_bytes())!=manifest['helpers']['tools/probes/prepare_wave42_source_qualification.py']:raise ValueError('unreviewed imported qualification helper')
 if runtime_package_sha256(q.historical)!=(old,233) or runtime_package_sha256(q.current)!=(new,237):raise ValueError('unreviewed exact runtime package')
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
 # Precisely review the additional fallback source change, not a package
 # hash allowlist. It must be the one P262 content-address replacement.
 orig=(q.historical/'ziwago/organism/flat.py').read_text();changed=(q.current/'ziwago/organism/flat.py').read_text()
 old_block='''                c_ids = [
                    tid for tid in u_ids
                    if len(self.decode_token(tid).strip(p_strip)) >= 4
                    and self.decode_token(tid).strip(p_strip).lower() not in stop_words
                ] or u_ids
'''
 new_block='''                # Use the same observed content addresses as ordinary clause
                # retrieval. A rejected CA3 match must not discard a valid
                # short lexical distinction (e.g. dry vs wet).
                c_ids = self.clause_content_ids(u_ids) or u_ids
'''
 if orig.count(old_block)!=1 or orig.replace(old_block,new_block)!=changed:raise ValueError('unreviewed fallback change')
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
 mesh_prefix='tools/probes/zano_research/';candidate_prefix='tools/probes/zano_research_hmt3_fallback_candidate/'
 for name,old_sha,_ in prior.MODULES:
  raw=payload[mesh_prefix+name]
  if sha(raw)!=old_sha:raise ValueError('unreviewed exact Mesh consumer input')
  if name=='native_factorized_dynamics.py':
   marker=prior.LEGACY_SOURCE_SHA256.encode();source=b['cortex/moe_cortex.py'].encode()
   if raw.count(marker)!=1:raise ValueError('legacy Mesh guard marker')
   raw=raw.replace(marker,source)
  if name=='__init__.py':
   helper=manifest['helpers']['tools/probes/prepare_wave42_source_qualification.py']
   raw+=f'''\n# Explicit current-source candidate guard, no historical namespace override.\nimport hashlib as _hashlib\nfrom pathlib import Path as _Path\nfrom tools.probes import prepare_wave42_source_qualification as _setup\nimport ziwago as _ziwago\n_root=_Path(__file__).resolve().parents[3]\n_helper=_Path(_setup.__file__).resolve()\nif (_helper!=_root/'tools/probes/prepare_wave42_source_qualification.py' or _hashlib.sha256(_helper.read_bytes()).hexdigest()!='{helper}' or _Path(_ziwago.__file__).resolve().parent!=_root/'ziwago' or _setup.runtime_package_sha256(_root)!=('{new}',237)):\n    raise ValueError('unreviewed current HMT3 fallback native package/consumer bytes')\ndel _hashlib,_Path,_setup,_ziwago,_root,_helper\n'''.encode()
  payload[candidate_prefix+name]=raw
 # Standalone destination only. No modification of original checkout/guards.
 q.dest.mkdir(parents=True);shutil.copytree(q.current/'ziwago',q.dest/'ziwago',ignore=shutil.ignore_patterns('__pycache__'))
 for path,raw in payload.items():f=q.dest/path;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(raw)
 receipt=dict(scope='unapproved detached current HMT3 fallback candidate',runtime=new,source_delta=delta,output_files={path:sha(raw)for path,raw in payload.items()})
 (q.dest/'CANDIDATE_MANIFEST.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n');print('generated exact current HMT3 candidate; run fresh qualification, no CI admission')
if __name__=='__main__':main()
