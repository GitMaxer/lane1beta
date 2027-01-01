from pathlib import Path
import json
D=Path(__file__).parent
if __name__=='__main__':
    cases=[json.loads(p.read_text())for p in sorted(D.glob('case_*.json'))];aggregate={}
    for mode in ('context','triple','staged','flat','concrete','bridge'):
        rows=[w['rows'][mode]for w in cases if mode in w['rows']];ok=[r for r in rows if r['status']=='issued'];aggregate[mode]=dict(cases=len(rows),admitted=len(ok),positive=sum(r.get('positive',0)for r in rows),negative=sum(r.get('negative',0)for r in rows),old_reused=sum(r.get('reused',0)for r in ok),old_unchanged=sum(r['old_unchanged']for r in ok),maximum_normal_plus_recovery_ms=max((r['normal']['ms']+(r['recovery']['elapsed_ms']if r['recovery']else 0)for r in rows),default=0))
    result=dict(cases=cases,aggregate=aggregate,bounds=json.loads((D/'bounds_results.json').read_text()),strong_bounds=json.loads((D/'strong_bounds_results.json').read_text()),final_replay=json.loads((D/'final_replay_results.json').read_text()),memory={p.stem:json.loads(p.read_text())for p in sorted(D.glob('memory_*.json'))});(D/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
