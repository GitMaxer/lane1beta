"""Detached actual-native TRN replay of measured old/new state and control factors."""
import argparse,itertools,json,hashlib
from pathlib import Path
import torch
from ziwago.thalamus.trn import TRN
from ziwago.memory.hippocampus import Hippocampus
from ziwago.config import HippocampusCfg
from drift import local
from competition import bipolar,pre_score
from probe import sha
def run(path,driftpath):
    d=json.load(open(path))['result'];other=json.load(open(driftpath))['result'];seed=d['seed']
    assert seed==other['seed']
    # Native geometry is unchanged through the actual <500 tick joint corpus;
    # reconstruct exact initialized geometry then verify every recorded field SHA.
    h=Hippocampus(HippocampusCfg(),seed+204)
    assert all(sha(getattr(h,k))==s for k,s in other['geometry'].items())
    anchors=[bipolar(torch.tensor([r['old_frames'][i]['ca3']['cue'] for r in d['rows']])) for i in (0,1)]
    rows=[]
    for r in d['rows']:
        owner=r['i']
        for stage in (0,1):
            old=r['old_frames'][stage];new=r['new_frames'][stage]
            fs=[old['relay_factors'],new['relay_factors']]
            assert old['input_sha']==new['input_sha']
            x=torch.tensor(old['physical_input']).abs()
            assert old['relay_factors']['fo']['mode']==new['relay_factors']['fo']['mode']=='tonic'
            obs={}
            for state,l6,ast,vig in itertools.product((0,1),repeat=4):
                t=TRN(len(x));prior=fs[state]['trn']['prior']
                t.act=torch.tensor(prior['act']);t.l6_dc=torch.tensor(prior['l6_dc']);t.elec_dc=torch.tensor(prior['elec_dc'])
                ap=fs[ast]['trn']['ast'];ap=None if ap is None else torch.tensor(ap)
                gate=t.step(torch.tensor(fs[l6]['trn']['l6']),ap,vigilance=fs[vig]['trn']['vigilance'],sensory_drive=x)
                key=''.join(map(str,(state,l6,ast,vig)))
                if key=='0000':assert torch.equal(gate,torch.tensor(fs[0]['trn']['gate']))
                if key=='1111':assert torch.equal(gate,torch.tensor(fs[1]['trn']['gate']))
                f=fs[0];relay=(torch.tensor(f['fo']['intrinsic'])*gate+f['higher_order_gain']*torch.tensor(f['ho']['output']))*f['criticality_gain']
                z=old['ca3'];p=local(h,relay,z['ach'],z['ado'],z['theta'])
                if key=='0000':assert sha(p['cue'])==old['ca3']['cue_sha']
                obs[key]=dict(score=pre_score(p['cue'],anchors[stage],owner),gate_cos=float(torch.nn.functional.cosine_similarity(gate,torch.tensor(f['trn']['gate']),dim=0)),gate_sha=sha(gate))
            def cos(k):
                a=torch.tensor(fs[0]['trn'][k]);b=torch.tensor(fs[1]['trn'][k])
                return float(torch.nn.functional.cosine_similarity(a,b,dim=0))
            rows.append(dict(owner=owner,stage=stage,prompt=r['prompt'],l6_cos=cos('l6'),ast_cos=cos('ast'),
                             old_vig=fs[0]['trn']['vigilance'],new_vig=fs[1]['trn']['vigilance'],variants=obs))
    return dict(seed=seed,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    runs=[run(a.dir/f'factor_{s}.json',a.dir/f'drift_{s}.json') for s in (135,137)]
    rows=[r for x in runs for r in x['rows']]
    metrics={}
    for k in rows[0]['variants']:
        x=[r['variants'][k] for r in rows]
        metrics[k]=dict(n=len(x),unique=sum(v['score']['unique'] for v in x),target=sum(v['score']['target'] for v in x)/len(x),
                        gate_cos=sum(v['gate_cos'] for v in x)/len(x))
    (a.dir/'trn_factor.json').write_text(json.dumps(dict(metrics=metrics,runs=runs),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps(metrics,indent=2))
