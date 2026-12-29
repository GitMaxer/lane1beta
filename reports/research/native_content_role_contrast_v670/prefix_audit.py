"""Read-only actual native free prefix/early stop audit (no forced-prefix rows)."""
import json,statistics
from pathlib import Path
base=Path(__file__).resolve().parent
raw=json.loads((base/'seed-6701.json').read_text());result={}
if raw['status']!='complete':raise ValueError('incomplete run')
for arm,m in raw['behavior'].items():
    groups={}
    for key,g in m['reports'].items():
        rows=[]
        for r in g['rows']:
            if not r['native_surface_verified']:raise ValueError('unqualified native surface')
            ds=r['raw_decisions'];first=ds[0];second=ds[1] if len(ds)>1 else None
            record=dict(case=r['case_id'],output=r['observed_output'],first_selected=first['selected'],first_eventful=first['eventful'],first_eos_margin=first['raw_eos']['eos_margin'],
                naturally_selected_I=first['eventful'] and first['selected']==314,second_selected=None if second is None else second['selected'],second_eventful=None if second is None else second['eventful'],second_eos_margin=None if second is None else second['raw_eos']['eos_margin'],
                second_eos_after_I=bool(second is not None and first['eventful'] and first['selected']==314 and second['eventful'] and second['selected']==50256),finish_reason=r['finish_reason'],completed_correct=r['completed_correct'])
            rows.append(record)
        follow=[r['second_eos_margin'] for r in rows if r['naturally_selected_I'] and r['second_eventful']]
        groups[key]=dict(n=len(rows),first_I=sum(r['naturally_selected_I'] for r in rows),second_event_after_I=len(follow),second_EOS_after_I=sum(r['second_eos_after_I'] for r in rows),median_second_margin_after_I=statistics.median(follow) if follow else None,rows=rows)
    result[arm]=groups
print(json.dumps(result,indent=2))
