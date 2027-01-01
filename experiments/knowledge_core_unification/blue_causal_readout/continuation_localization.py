"""Observational localization from real upstream receipts, not an intervention."""
import argparse,json,math
from pathlib import Path
from qualification_gate import load, exact

def localize(r):
    pre={x['key']:x for x in r['pre']}
    new=[x for x in r['final'] if x['expected']!=pre[x['key']]['expected']]
    old=[x for x in r['final'] if x['expected']==pre[x['key']]['expected']]
    positions=[]
    for pos in range(max((len(x['paths']) for x in new),default=0)):
        rows=[(x,x['paths'][pos]) for x in new if len(x['paths'])>pos]
        ports=[w for x,_ in rows for w in x['port_windows'] if w['position']==pos]
        paths=[p for _,p in rows]
        fields=('physical','read','scores','actual_read','winner')
        uniq={k:len({p[k] for p in paths}) for k in fields}
        uniq['drive']=len({tuple(w['drive'] for w in p['windows']) for p in paths})
        uniq['port_ca3']=len({w['ca3'] for w in ports})
        uniq['port_mesh']=len({tuple(f['mesh'] for f in w['frames']) for w in ports})
        positions.append(dict(position=pos, n=len(rows), unique=uniq, port_n=len(ports),
                              physical_events=sum(bool(p['event']) for p in paths),
                              positive_spike_windows=sum(w['spikes']>0 for p in paths for w in p['windows']),
                              masked=sum(p['mask'] is not None for p in paths),
                              correct_token=sum(len(x['expected'])>pos and p['winner']==x['expected'][pos] for x,p in rows),
                              eos_margin_range=[min(p['eos_margin'] for p in paths),max(p['eos_margin'] for p in paths)]))
    dose=[d for x in r['final'] for w in x['port_windows'] for d in w['deliveries']]
    if any(not math.isfinite(d['dose']) or d['dose']<0 for d in dose):raise ValueError('invalid dose')
    return dict(seed=r['seed'],arm=r['arm'],policy=r.get('sensory_policy','legacy_witness'),
                old_exact=[sum(map(exact,old)),len(old)], new_exact=[sum(map(exact,new)),len(new)],
                new_hkb_sources=len({x['hkb_source'] for x in new if x['hkb_source']}),
                new_outputs=len({tuple(x['ids']) for x in new}),
                new_correct_first=sum(bool(x['ids']) and x['ids'][0]==x['expected'][0] for x in new),
                new_correct_first_and_second=sum(len(x['ids'])>=2 and x['ids'][:2]==x['expected'][:2] for x in new),
                new_eos=sum(x['finish']=='learned_eos' for x in new),
                initial_W=r['initial_W'],pretrained_W=r['pretrained_W'],trained_W=r['trained_W'],
                final_ticks=sum(x['ticks'] for x in r['final']),
                delivered_rows=len(dose),positive_dose_count=sum(d['dose']>0 for d in dose),
                total_dose=sum(d['dose'] for d in dose),positions=positions)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    reports=[]
    for path in a.paths:
        for name,sha,r in load(path):
            reports.append(dict(artifact=path.name,receipt_sha256=sha,**localize(r)))
    result=json.dumps(reports,indent=2)+'\n'
    if a.output:a.output.write_text(result)
    else:print(result,end='')
