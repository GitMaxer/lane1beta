"""Conditional actual-evidence admission. No organism owner is constructed here."""
import argparse,hashlib,json
from pathlib import Path
from history_m0 import HistoricalM0,PREFIX_SHA,FULL_V22_SHA
V22_PREFLIGHT_SHA='a44668b1b626ef823741e3babe392e19b033261bf5aec91e4b11e36c04645974'
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(path):
 dg=hashlib.sha256()
 with Path(path).open('rb')as f:
  for b in iter(lambda:f.read(1<<20),b''):dg.update(b)
 return dg.hexdigest()
def load_json(p):return json.loads(Path(p).read_text())
def last_terminal(path):
 z=None
 for l in Path(path).open('rb'):
  try:r=json.loads(l)
  except json.JSONDecodeError:raise RuntimeError('invalid native raw boundary')
  if r['stage']=='terminal':z=r
 req(z is not None and r['stage']=='terminal' and z['status']=='COMPLETE','complete actual terminal required')
 return z
def make_seal(v22_raw,g15_raw,preflight,vocab,dest):
 # Independent original auditors, frozen by their original/source manifests.
 import audit_v22,audit_property
 req(sha(v22_raw)==FULL_V22_SHA and sha(preflight)==V22_PREFLIGHT_SHA,'exact finalized V22 raw and frozen preflight SHA')
 HistoricalM0(v22_raw)
 a=audit_v22.audit(v22_raw,preflight,vocab)
 b=audit_property.audit(g15_raw)
 v22_ok=bool(a['complete']and a['structural_pass']and a['strict_mirrored_role_fact_gate'])
 g15_ok=bool(b['terminal']['status']=='COMPLETE'and b['terminal']['qualified_candidate_on_this_seed'])
 dest=Path(dest);req(not dest.exists(),'fresh evidence seal directory');dest.mkdir()
 ap=dest/'V22_INDEPENDENT_AUDIT.json';bp=dest/'G15_INDEPENDENT_AUDIT.json'
 for p,d in ((ap,a),(bp,b)):
  with p.open('x')as f:json.dump(d,f,sort_keys=True,allow_nan=False,indent=2)
 vsha=sha(v22_raw);gsha=sha(g15_raw)
 req(a['raw_sha']==vsha and b['raw_sha256']==gsha,'independent audits bound to actual full raw')
 seal=dict(schema='mixed_continual_eligibility_v1',V22_full_raw_sha=vsha,G15_full_raw_sha=gsha,V22_independent_audit_sha=sha(ap),G15_independent_audit_sha=sha(bp),V22_preflight_sha=sha(preflight),V22_history_prefix_sha=PREFIX_SHA,V22_strict_mirror_gate=v22_ok,G15_strict_local_candidate_gate=g15_ok,eligible=v22_ok and g15_ok,release_permitted=False)
 with (dest/'ELIGIBILITY.json').open('x')as f:json.dump(seal,f,sort_keys=True,indent=2)
 return seal
def require_seal(v22_raw,g15_raw,seal_dir):
 p=Path(seal_dir);s=load_json(p/'ELIGIBILITY.json');a=load_json(p/'V22_INDEPENDENT_AUDIT.json');b=load_json(p/'G15_INDEPENDENT_AUDIT.json')
 req(s['schema']=='mixed_continual_eligibility_v1' and s['V22_history_prefix_sha']==PREFIX_SHA and s['V22_preflight_sha']==V22_PREFLIGHT_SHA and not s['release_permitted'],'exact mixed eligibility contract')
 req(s['V22_full_raw_sha']==sha(v22_raw)==a['raw_sha']==FULL_V22_SHA and s['G15_full_raw_sha']==sha(g15_raw)==b['raw_sha256']and s['V22_independent_audit_sha']==sha(p/'V22_INDEPENDENT_AUDIT.json')and s['G15_independent_audit_sha']==sha(p/'G15_INDEPENDENT_AUDIT.json'),'sealed full original raw and independent audit')
 HistoricalM0(v22_raw)
 v=last_terminal(v22_raw);g=last_terminal(g15_raw)
 req(v['same_owner']and not v['release_permitted'] and g['same_owner']and not g['release_permitted'],'actual donor terminal exact pristine owner and no release')
 v_ok=bool(a['complete']and a['structural_pass']and a['strict_mirrored_role_fact_gate'])
 g_ok=bool(b['terminal']['status']=='COMPLETE'and b['terminal']['qualified_candidate_on_this_seed']and g['qualified_candidate_on_this_seed'])
 req(s['V22_strict_mirror_gate']==v_ok and s['G15_strict_local_candidate_gate']==g_ok and s['eligible']==(v_ok and g_ok)and v_ok and g_ok,'conditional native allocation REFUSED: actual strict V22 and G15 gates both required')
 return dict(seal_sha=sha(p/'ELIGIBILITY.json'),**s)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--v22-raw',required=True,type=Path);p.add_argument('--g15-raw',required=True,type=Path);p.add_argument('--preflight',required=True,type=Path);p.add_argument('--vocab',required=True,type=Path);p.add_argument('--dest',required=True,type=Path);a=p.parse_args()
 print(json.dumps(make_seal(a.v22_raw,a.g15_raw,a.preflight,a.vocab,a.dest),sort_keys=True))
