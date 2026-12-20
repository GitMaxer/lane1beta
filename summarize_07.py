from pathlib import Path
import json,statistics as st
ROOT=Path(__file__).resolve().parent/'results'
def load(name):return json.loads((ROOT/name).read_text())['runs']
def summarize(name):
    r=load(name);out={}
    for key in r[0]['results']:
        out[key]={t:{'accuracy':st.mean(x['results'][key][t]['temporal']['test']['accuracy'] for x in r),'loss':st.mean(x['results'][key][t]['temporal']['test']['loss'] for x in r)} for t in ('recognition','next_token')}
        if 'regularized_temporal' in r[0]['results'][key]['next_token']:
            out[key]['regularized_next']={m:st.mean(x['results'][key]['next_token']['regularized_temporal']['test'][m] for x in r) for m in ('accuracy','loss')}
            out[key]['regularized_next']['l2']=[x['results'][key]['next_token']['regularized_temporal']['l2'] for x in r]
        if key in r[0]['graphs']:
            out[key]['sem']={t:sum(x['graphs'][key][t] for x in r) for t in ('train_sem_events','test_sem_events','prefix_test_events')}
            out[key]['sem']['contacts']=sum(len(x['graphs'][key]['graph'][0]) for x in r)
            if 'same_head_sem_masked' in r[0]['results'][key]['next_token']['temporal']:
                out[key]['masked_next_accuracy']=st.mean(x['results'][key]['next_token']['temporal']['same_head_sem_masked']['accuracy'] for x in r)
    if r[0].get('lexical'):out['lexical']={m:st.mean(x['lexical'][m] for x in r) for m in ('accuracy','loss')}
    return out
r=load('motif_07.json');motif={}
for power,tdr in ((1.,True),(.25,True),(.25,False)):
    a=[x for x in r if (x['power'],x['tdr'])==(power,tdr)]
    motif[f'{power:g}_tdr_{tdr}']={'runs':len(a),'accuracy':st.mean(x['full']['accuracy'] for x in a),'base_only':st.mean(x['base_only']['accuracy'] for x in a),'full_prefix_base':st.mean(x['full_prefix_base']['accuracy'] for x in a),'events':sum(x['events'] for x in a)}
repeat=ROOT/'repeat_07.json';rep=None
if repeat.exists():
    a,b=load('functional_07.json'),load('repeat_07.json')
    rep=all({k:v for k,v in x.items() if k!='seconds'}=={k:v for k,v in y.items() if k!='seconds'} for x,y in zip(a,b)) and len(a)==len(b)
    assert rep
out={'pilot':summarize('pilot_07.json'),'independent':summarize('functional_07.json'),'motif':motif,'host_ticks':sum(x['ticks'] for x in load('capture_07.json')),'controlled_ticks':sum(x['ticks'] for x in r),'repeat_exact_except_seconds':rep}
(ROOT/'summary_07.json').write_text(json.dumps(out,indent=2,allow_nan=False))
