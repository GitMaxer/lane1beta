"""Cross-check first three exact native training signatures to P52 repeat pre-intervention donor.
No new independent donor: same known seed and same three-wave schedule.
"""
import argparse,gzip,hashlib,json
from pathlib import Path
def signature(w):
    rows=[]
    for r in w['records']:
        k=r.get('stage')
        if k=='writer':
            c=r['receipt'];rows.append((k,c['lesson_id'],c['position'],c['scored'],c['ticks'],c['w_before'],c['w_after'],c['matrix_before'],c['matrix_after']))
        elif k=='relation_token_result':
            rows.append((k,r['source'],r['pos'],r['clock_before'],r['clock_after'],r['score_f32_sha256'],r['eventful'],r['raw_winner']))
        elif k=='relation_native_trace':
            rows.append((k,r['source'],r['row'],r['actual_training_target_ids'],r['event_id'],r['native_status'] if 'native_status' in r else r['status']))
    return rows
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def compare(raw,prior):
    first=[]
    with gzip.open(raw,'rb')as f:
        for l in f:
            x=json.loads(l)
            if all(k in x for k in ('wave','records','bank','actual')):
                first.append(x)
            if len(first)==3:break
    old=[]
    with Path(prior).open('rb') as f:
        for l in f:
            old.append(json.loads(l))
            if len(old)==3:break
    assert len(first)==len(old)==3
    rows=[]
    for a,b in zip(first,old):
        x,y=signature(a),signature(b)
        rows.append(dict(wave=a['wave'],rows=len(x),p60_signature_sha256=digest(x),prior_signature_sha256=digest(y),equal=x==y))
    return dict(reference='P52 repeat seed2963 dose, waves1–3 before distinct trajectory intervention',prior_file_sha256=hashlib.sha256(Path(prior).read_bytes()).hexdigest(),wave_signatures=rows,all_exact=all(r['equal'] for r in rows),release=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('prior',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(compare(a.raw,a.prior),sort_keys=True,indent=2)+'\n')
