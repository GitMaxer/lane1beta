"""Actual source guarded cold checkpoint after exact shared roster transport."""
import json,sys
from pathlib import Path
from .bench_branch_checkpoint import run
if __name__=='__main__':
    pairs=((int(sys.argv[1]),sys.argv[2]),)if len(sys.argv)>1 else ((287741,'flat'),(287743,'compact'))
    for seed,rep in pairs:
        r=run(seed,rep,transport=True);Path('roster_checkpoint_'+str(seed)+'.json').write_text(json.dumps(r,indent=2)+'\n')
