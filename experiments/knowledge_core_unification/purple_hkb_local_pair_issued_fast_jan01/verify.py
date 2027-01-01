import json
from pathlib import Path

def _check(ok):
    if not ok:raise ValueError("actual record invariant failed")

def main():
    p=Path(__file__).parent
    records=[json.loads(f.read_text()) for f in sorted(p.glob('final_*.json'))]
    _check(len(records)==3)
    for d in records:
        _check(all(d['negative'].values()))
        _check(d['classic_model']==3925 and d['fast_model']==3985)
        _check(d['external']['snapshot']==157 and d['external']['old_handles']==1668)
        _check(d['initial_performance']['scope_counts']==dict(near_exact=32,refused=0,wrong=0))
        for k,s in enumerate(d['stages']):
            _check(s['exact_all'] and s['category']==k)
            _check(s['old_snapshot_current']==list(range(k+1,16)) and s['new_snapshot_current']==list(range(16)))
            _check(s['performance']['scope_counts']==dict(near_exact=32,refused=0,wrong=0))
        _check(set(d['final_audit'])=={'inventory','model'})
    print('3 locked actual records verified')
if __name__=='__main__':main()
