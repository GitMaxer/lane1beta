from pathlib import Path
import json,sys
from verify_score_alignment_fork import reconstruct
from audit_exact_credit_replay import audit
if __name__=='__main__':
    source,out,archive,manifest,assets=map(Path,sys.argv[1:]);x=json.loads(source.read_text());W,pins=reconstruct(x,archive,manifest,assets)
    a=x['B_arms']['train_gate_zero'];d=audit(a,W,W,x['A']+x['AH']+x['B']+x['BH'])
    out.write_text(json.dumps(dict(status='complete',reconstructed=pins,rows=d,no_native_return=True),indent=2)+'\n')
