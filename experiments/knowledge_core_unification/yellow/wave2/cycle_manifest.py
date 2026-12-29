"""Aggregate completed qualified native evidence only. No raw owner execution."""
import argparse,hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
PHASES={'y08':(6,54),'y10':(6,62),'y12':(2,98),'y15':(6,54),'y16':(2,50),'y18':(6,62)}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def run():
    output={}
    all_totals=dict(owners=0,train_ticks=0,eval_ticks=0,captured_events=0,score_vectors=0,typed_arrays=0,raw_bytes=0,archive_bytes=0,free_panels=0)
    for name,(expected,panels)in PHASES.items():
        folder=BASE/name/'evidence';rows=[]
        for p in sorted(folder.glob('*.audit.json')):
            r=json.loads(p.read_bytes())
            if not r.get('status','').startswith('INDEPENDENT_')or not r['status'].endswith('_PASS'):continue
            base=r['geometry']if name=='y18'else r
            z=folder/(p.name.removesuffix('.audit.json')+'.native.zip')
            if not z.is_file():raise RuntimeError('missing exact native archive '+z.name)
            import zipfile
            with zipfile.ZipFile(z)as zip:
                m=json.loads(zip.read('manifest.json'))
            if m['raw_sha256']!=base['raw_sha256']or m['raw_bytes']!=base['raw_bytes']:raise RuntimeError('raw audit/archive mismatch '+z.name)
            row={k:base[k]for k in ('seed','raw_sha256','train_ticks','eval_ticks','captured_events','score_vectors','typed_arrays','raw_bytes')}
            row.update(regime=base.get('regime'),panels=base.get('panels'),archive_bytes=z.stat().st_size,archive_sha256=sha(z),audit_file=p.name,free_panels=panels)
            rows.append(row)
        counts=dict(owners=len(rows));counts.update({k:sum(r[k]for r in rows)for k in all_totals if k!='owners'})
        output[name]=dict(expected=expected,qualified=len(rows),totals=counts,arms=rows)
        for k,v in counts.items():all_totals[k]+=v
    return dict(status='COMPLETE'if all(r['qualified']==r['expected']for r in output.values())else'PARTIAL',totals=all_totals,phases=output,failed_attempts_excluded=True,execution_permitted=False,release_permitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    res=run()
    with a.out.open('x')as f:json.dump(res,f,sort_keys=True,indent=2);f.write('\n')
    print(res['status'],res['totals'])
