"""Compact fixed-cohort audits; no raw source/model evidence."""
import json,sys
from pathlib import Path
from fractions import Fraction as F
SEEDS=(28551,28553,28557)

def summary(directory,seeds=SEEDS):
    out=dict(owners=[],attempted=len(seeds),admission_counts={},committed=0,speculative=0,actual_crossings=0,max_prediction_error=0.,frozen_qualified=0,predicted_qualified=0,sham_qualified=0,actual_rescues=0,strict_matched_shams=0)
    for seed in seeds:
        d=json.loads((directory/f'{seed}.audit.json').read_text());assert d['status']=='complete' and d['seed']==seed
        out['committed']+=d['committed'];out['speculative']+=d['speculative'];s=d['admission'];out['admission_counts'][s]=out['admission_counts'].get(s,0)+1
        row={k:v for k,v in d.items() if k!='arms'};row['arms']={}
        if d['arms']:
            out['actual_crossings']+=bool(d['actual_current_unsafe'] and d['actual_pre_safe']);out['max_prediction_error']=max(out['max_prediction_error'],d['max_prediction_error']);a=d['arms'];f,p,h=(a[k] for k in ('frozen_stock','predicted_stock','predicted_sham'));q=lambda x:x['status']=='qualified_support_assisted'
            out['frozen_qualified']+=q(f);out['predicted_qualified']+=q(p);out['sham_qualified']+=q(h);out['actual_rescues']+=q(p) and not q(f)
            strict='spent' in p and 'spent' in h and F(*p['spent'])==F(*h['spent']) and p['ticks']==h['ticks'] and d['matched_root'];out['strict_matched_shams']+=strict;row['strict_matched_sham']=bool(strict)
            for k,v in a.items():row['arms'][k]={x:y for x,y in v.items() if x not in ('active_sets',)}
        out['owners'].append(row)
    out['physical_computations']=out['committed']+out['speculative'];return out
if __name__=='__main__':print(json.dumps(summary(Path(sys.argv[1])),indent=2))
