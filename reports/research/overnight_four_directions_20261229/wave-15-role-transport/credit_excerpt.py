"""Small transparent receipts for actual credit and contextual transfer."""
import json,collections,argparse
from pathlib import Path
from summarize import first,current
def select_role(r):
    by=collections.defaultdict(list)
    for x in r['queries']:by[x['i']].append(x)
    groups=list(by.values());corrected=[g for g in groups if g[0]['target'] is not None and g[0]['decoder']!=[g[0]['target'],50256] and next(x for x in g if x['arm']=='head')['decoder']==[g[0]['target'],50256]]
    neg=[g for g in groups if g[0]['variant']=='ambiguous'];result=[]
    for group in [*(corrected[:1]),*(neg[:1])]:
        a=group[0];rr=[]
        for x in group:
            if x['arm'] not in ('stock','guard','memory_off','head'):continue
            pp=[]
            for d in x['distributions']:
                pp.append(dict(pos=d['pos'],prefix=d['prefix'],ids=d['ids'],logits=d['logits'],rank=d.get('rank'),top=d['top'],argmax=d['decision_argmax'],vocab_size=d['vocab_size'],logits_sha=d['full_logit_sha'],
                               head=d['episodic']['head'],evidence=d['evidence'],pre_sha=d['transmit']['pre_sha'],post_sha=d['transmit']['post_sha'],spikes=d['spikes'],winners=d['winners']))
            rr.append(dict(arm=x['arm'],decoder=x['decoder'],call=current(x),prep=[e for e in x['events'] if e['phase']=='source'],distributions=pp))
        result.append(dict(seed=r['seed'],source=a['source'],history=[x['text'] for x in a['history']],target=a['target'],target_owner=a['target_owner'],variant=a['variant'],arms=rr))
    return result
def credit(r):
    return dict(seed=r['seed'],alpha=r.get('alpha',1.),restore_current=r.get('restore_current',False),final=[{k:x[k] for k in ('prompt','history','expect','decision','correct')} for x in r['final']],
                eos_updates=[{k:v for k,v in x.items() if k not in ('current','projected')} for x in r['updates'] if x['target']==50256 and 'prior_margin_before' in x][:3])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',required=True,type=Path);a=p.parse_args();d=a.dir
    roles=[json.loads(f.read_text())['result'] for f in sorted(d.glob('credit_role_*.json'))];rs=[v for r in roles if r['eligible'] for v in select_role(r)]
    cs=[credit(json.loads((d/f).read_text())['result']) for f in ('credit_180_a0.0.json','credit_180_restore.json','credit_175_a0.75.json','credit_176_a0.75.json')]
    (d/'credit_evidence_excerpt.json').write_text(json.dumps(dict(role=rs,credit=cs),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
