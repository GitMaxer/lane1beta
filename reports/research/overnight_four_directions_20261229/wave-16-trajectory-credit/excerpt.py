"""Small transparent selected actual position/physical recovery/credit receipts."""
import argparse,collections,json
from pathlib import Path
def select_query(q):
    ds=[]
    for d in q['distributions']:
        ds.append(dict(pos=d['pos'],prefix=d['prefix'],target=d.get('target'),rank=d.get('rank'),top=d['top'],full_logit_sha=d['full_logit_sha'],fresh=d['fresh'],
                       input=d['input'],spikes=d['spikes'],winners=d['winners'],raw_evidence=[dict(status=e['raw_status'],votes=e['raw_votes'],owners=e['raw_diagnostics'].get('recalled_episode_ids')) for e in d['evidence']],
                       actual_evidence=[dict(status=e['status'],votes=e['votes'],head=e['head'],head_ancestry=e['head_ancestry'],position=e['diagnostics'].get('trajectory_reference')) for e in d['evidence']]))
    return dict(arm=q['arm'],expected=q.get('expected'),decoder=q['decoder'],lease_owner=q.get('lease_owner'),source_calls=[{k:v for k,v in c.items() if k!='proposed'} for c in q['calls'] if c.get('phase')=='source'],
                source_prep=[x for x in q['events'] if x['phase']=='source'],distributions=ds)
def evaluate(d):
    ex=[]
    for f in ('position_182_standard.json','position_184_recovery.json'):
        r=json.loads((d/f).read_text())['result'];by=collections.defaultdict(list)
        for q in r['queries']:by[q['i']].append(q)
        chosen=[g for g in by.values() if g[0]['expected'] and g[0]['decoder']!=g[0]['expected'] and next(q for q in g if q['arm']=='position_lease')['decoder']==g[0]['expected']]
        neg=[g for g in by.values() if g[0]['variant']=='ambiguous']
        for g in [*(chosen[:1]),*(neg[:1])]:
            ex.append(dict(file=f,source=g[0]['source'],history=[x['text'] for x in g[0]['history']],target_owner=g[0]['target_owner'],arms=[select_query(q) for q in g if q['arm'] in ('stock','lease','position_native','position_lease')]))
    t=json.loads((d/'position_teacher.json').read_text())['result'];teacher=[select_query(q) for q in t['queries'] if q['i']==0 and q['arm'] in ('lease','position_lease')]
    rec=json.loads((d/'recovery.json').read_text())['result'];recover=[]
    for x in rec['queries'][:2]:
        recover.append(dict(extra_windows=x['extra_windows'],expect=x['expect'],decision=x['decision'],finish=x['finish'],ticks=x['ticks'],recovery=x['recovery'],rows=[{k:v for k,v in r.items() if k not in ('read','features')} for r in x['rows']]))
    (d/'evidence_excerpt.json').write_text(json.dumps(dict(trajectory=ex,teacher=teacher,recovery=recover),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',required=True,type=Path);a=p.parse_args();evaluate(a.dir)
