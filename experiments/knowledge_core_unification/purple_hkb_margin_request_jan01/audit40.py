"""Final local audit of prior sealed child research artifacts, no remote access or writes."""
from pathlib import Path
from hashlib import sha256
import subprocess,json
ROOT=Path(__file__).parent.parent

def verify(dir,manifest):
 p=dir/manifest;n=len(p.read_text().splitlines());r=subprocess.run(['sha256sum','-c','--quiet',manifest],cwd=dir,capture_output=True,text=True);return dict(directory=dir.name,manifest=manifest,files=n,verified=r.returncode==0,diagnostic=(r.stdout+r.stderr)[-1000:] if r.returncode else '')
if __name__=='__main__':
 roots=[ROOT/'purple-proof-dag-jan01']+sorted(ROOT.glob('purple-hkb-*jan01'));rows=[]
 for d in roots:
  if d.name=='purple-hkb-margin-request-jan01':continue
  if (d/'SHA256SUMS').is_file():rows.append(verify(d,'SHA256SUMS'))
 for name in ('DATA_SHA256','REPORT_SHA256','LOCK_CODE.sha256'):
  rows.append(verify(ROOT/'purple-hkb-uncertainty-jan01',name))
 legacy=[]
 for d in (ROOT/'purple-resonator-jan01',ROOT/'purple-role-certificate-jan01'):
  for p in sorted(d.iterdir()):
   if p.is_file():legacy.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha256(p.read_bytes()).hexdigest()))
 result=dict(manifests=len(rows),listed_files=sum(r['files'] for r in rows),verified_manifests=sum(r['verified'] for r in rows),all_verified=all(r['verified'] for r in rows),rows=rows,legacy_current_snapshot_only=legacy,legacy_note='W1/W2 original local manifest unavailable; current SHA snapshot only, not prior-integrity attestation. Earlier artifacts delivered parent. W4 separate legacy manifests verified. W40 current seal verified separately after publication-ready manifest construction.')
 if not result['all_verified']:raise ValueError('prior sealed dependency audit failed')
 Path('prior-seals-audit.json').write_text(json.dumps(result,indent=1,sort_keys=True));print(json.dumps({k:v for k,v in result.items() if k not in ('rows','legacy_current_snapshot_only')},indent=1))
