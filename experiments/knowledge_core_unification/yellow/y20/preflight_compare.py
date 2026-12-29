"""Preserve failed evidence-cap preflight; verify retry used same pristine source."""
import argparse,hashlib,json
from pathlib import Path
def read(p):
    h=hashlib.sha256();a=[]
    with p.open('rb') as f:
        for l in f:h.update(l);a.append(json.loads(l))
    return h.hexdigest(),a
def req(v,m):
    if not v:raise RuntimeError(m)
def compare(f,p):
    fh,a=read(f);ph,b=read(p)
    req(a[-1]['status']=='FAIL'and a[-1]['error']=='unexpected capture tensor'and b[-1]['status']=='COMPLETE','fixed capture-only failure and valid complete retry')
    req(a[0]==b[0],'exact same pristine start')
    for stage in ('initial_anchor','panel','relation_token_result'):
        x=[v for v in a if v['stage']==stage];y=[v for v in b if v['stage']==stage]
        req(x==y[:len(x)],'same prior actual '+stage)
    return dict(seed=a[0]['seed'],regime=a[0]['regime'],failed_sha256=fh,retry_sha256=ph,initial_anchor=next(v['sha256']for v in a if v['stage']=='initial_anchor'),pristine_panels=sum(v['stage']=='panel'for v in a),native_token_results=sum(v['stage']=='relation_token_result'for v in a),failure=a[-1],qualification=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('failed',type=Path);p.add_argument('retry',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    o=[compare(f,a.retry/f.name)for f in sorted(a.failed.glob('*.jsonl'))];req(len(o)==4,'all failed starts')
    with a.out.open('x')as f:json.dump(o,f,indent=2,sort_keys=True);f.write('\n')
    print('four failed preflights preserved, same prior actual source and native read')
if __name__=='__main__':main()
