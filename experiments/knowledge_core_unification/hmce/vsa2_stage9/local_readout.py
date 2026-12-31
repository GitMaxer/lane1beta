"""Factor-local context selection on actual BPE sensor input.

No time-word lexicon, semantic dictionary, label-dependent window, teacher
target at read time or expansion of the canonical 64-axis schema. Fit-only
projection, calibration-only selection of one bounded context window per
factor. The evaluations are candidate-only.
"""
import argparse,json,random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ..vsa2_stage3.native_input import ROOT,ASSETS,clocks
from ..vsa2_stage6.corpus import Row,FIELDS
from ..vsa2_stage6.polysemy import observe,unit,lex_features
from ..vsa2_stage8.acquisition import (Data,dataset,PHASES,WORDS,phase_field,merge,
    hkb,candidate,factor_name,key_field)
from ...hkb.lattice import Field
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
# Independent held lexical families. Not used in fit/cal, fixed before experiment.
NEW={
'charge':{
'electric':('The workshop must charge its portable power pack.','Workers charge the spare cell from a solar panel.','A charger can charge a new capacitor.'),
'legal':('Investigators may charge the arrested individual with theft.','The magistrate can charge an accomplice under the law.','The authorities may charge the alleged offender with a crime.'),
'financial':('A depot may charge a customer for storage.','The shop can charge a buyer for delivery.','A rental firm will charge an extra amount on the invoice.')},
'draw':{
'art':('A pupil can draw a portrait using a pencil.','The painter may draw a bird on the canvas.','Students draw a map with colored chalk.'),
'pull':('A sailor may draw the chain toward the boat.','The pump can draw gasoline into the chamber.','A tractor will draw the cart through the gate.'),
'attract':('A public lecture may draw a crowd of visitors.','The spectacle can draw tourists to the square.','The performance will draw a large gathering.')},
'file':{
'archive':('The office may file records in a numbered folder.','A clerk must file the memoranda by date.','The secretary will file documents in the drawer.'),
'legal':('The lawyer may file a motion before the judge.','A claimant can file an application with the tribunal.','The solicitor will file a formal complaint in court.'),
'abrasion':('The craftsperson may file a rough tooth on the gear.','A smith can file the metal surface even.','The machinist will file the irregular edge of the plate.')}}
PREFIXES=('On yesterday’s shift,','Today at noon,','Tomorrow morning,')
# Explicit ASCII to preserve native original byte alignment verification.
PREFIXES=tuple(p.replace('’',"'") for p in PREFIXES)
def fresh():
    out=[]
    for w in WORDS:
        for i,(sense,ts) in enumerate(NEW[w].items()):
            f=Field(tuple(sorted(FIELDS[sense])))
            for j,text in enumerate(ts):
                t=PREFIXES[j]+' '+text[0].lower()+text[1:]
                out.append(Data(Row(f's9:{w}:{sense}:{j}','held',w,sense,t,f),PHASES[j],f,phase_field(PHASES[j]),j==(i+2)%3))
        # Unclear sense, even with temporal hints, and clear sense without time.
        for j,t in enumerate((f'Today at dawn, someone may {w} it.',f'Please explain why they {w} something.',f'The note says that they might {w} later.')):
            out.append(Data(Row(f's9:{w}:unknown:{j}','held_unknown',w,None,t,None),None,None,None))
    return tuple(out)

WINDOWS=('whole','head3','head5','head8','near4','tail','body')
def views(c,row):
    s,e=observe(c,row);lo,hi=s.span
    v=np.stack([c.get_vec64(i).detach().float().cpu().numpy() for i in s.ids])
    ix=np.r_[np.arange(lo),np.arange(hi,len(v))]
    # "body" excludes first 5 tokens generically; never selects by known label.
    spans={'whole':ix,'head3':np.arange(min(3,lo)), 'head5':np.arange(min(5,lo)), 'head8':np.arange(min(8,lo)),
           'near4':np.r_[np.arange(max(0,lo-4),lo),np.arange(hi,min(hi+4,len(v)))],
           'tail':np.arange(hi,len(v)),'body':ix[ix>=5]}
    out={}
    for name,i in spans.items():
        i=i.astype(int)
        if not len(i):
            native=np.zeros(64);lex=np.zeros(768)
        else:
            native=unit(v[i].mean(0))
            ids=tuple(s.ids[int(j)] for j in i)
            lex=lex_features(' '.join(c.decode_tokens([k]) for k in ids),ids)
        out[name]=(native,lex)
    return s,e,out

@dataclass(frozen=True)
class Linear:
    keys:tuple
    fields:tuple
    x:np.ndarray
    alpha:np.ndarray
    threshold:float
    margin:float
    window:str
    mode:str
    valid:int
    def raw(self,vs):
        q=feature(vs[self.window],self.mode)
        z=self.x@q
        y=(z+.25)@self.alpha
        k=int(np.argmax(y));m=float(y[k]-np.partition(y,-2)[-2])
        return k,float(y[k]),m
    def read(self,vs):
        k,s,m=self.raw(vs)
        return self.fields[k] if self.fields[k] is not None and s>=self.threshold and m>=self.margin else None

def feature(v,mode):
    a,b=v
    if mode=='native':return a
    if mode=='lexical':return b
    if mode=='hybrid':return np.r_[.5*a,np.sqrt(.75)*b]
    raise ValueError('mode')

def freeze(x):
    a=np.asarray(x,dtype='<f8');assert np.isfinite(a).all()
    return np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape)

def fit(fit_rows,cal_rows,window,mode):
    # Rows: immutable observed feature view + independent typed annotation.
    keys=tuple(sorted({key_field(f) for _,f in fit_rows if f is not None}))+ (None,)
    index={k:i for i,k in enumerate(keys)};fields=tuple(Field(k) if k is not None else None for k in keys)
    x=np.stack([feature(v[window],mode) for v,f in fit_rows]);y=np.eye(len(keys))[[index[key_field(f)] for v,f in fit_rows]]
    a=np.linalg.solve(x@x.T+.25+.35*np.eye(len(x)),y)
    x,a=freeze(x),freeze(a)
    base=Linear(keys,fields,x,a,np.inf,np.inf,window,mode,0)
    obs=[(base.raw(v),index[key_field(f)]) for v,f in cal_rows]
    scores=np.array([r[1] for r,k in obs]);margins=np.array([r[2] for r,k in obs])
    valid=np.array([r[0]==k and k!=len(keys)-1 for r,k in obs]);known=np.array([r[0]!=len(keys)-1 for r,k in obs])
    best=None
    for s in np.unique(scores[valid]):
        for m in np.unique(margins[valid]):
            ok=known & (scores>=s-1e-12)&(margins>=m-1e-12)
            if (ok&~valid).any():continue
            val=(int(ok.sum()),float(m),float(s))
            if best is None or val>best:best=val
    return base if best is None else Linear(keys,fields,x,a,best[2]-1e-12,best[1]-1e-12,window,mode,best[0])

def choose(fit_rows,cal_rows,mode,local):
    models=[fit(fit_rows,cal_rows,w,mode) for w in WINDOWS if local or w=='whole']
    return max(models,key=lambda m:(m.valid,-WINDOWS.index(m.window)))

def run(seed,fp):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        start=clocks(c);dev=[d for d in dataset() if not d.row.split.startswith('held')];held=list(fresh());assert not ({d.row.text for d in dev}&{d.row.text for d in held})
        data=[];tokens=events=0
        for d in dev+held:
            s,e,vs=views(c,d.row);tokens+=len(s.ids);events+=e;data.append((d,s,vs))
        owner,mem,fields,ledger=hkb([(d,s) for d,s,v in data],seed);anchor=owner.digest()
        def subset(p,split):
            return [(v,d.phase_field if p=='phase' else d.sense_field) for d,s,v in data if (p=='phase' or p==factor_name(d.row.predicate)) and d.row.split in (split,split+'_unknown')]
        summaries={}
        for mode in ('native','lexical','hybrid'):
            for local in (False,True):
                arm=mode+('-local' if local else '-whole')
                models={p:choose(subset(p,'fit'),subset(p,'cal'),mode,local) for p in ('phase',*(factor_name(w) for w in WORDS))}
                count=Counter();raw=Counter()
                for d,s,v in data:
                    if not d.row.split.startswith('held'):continue
                    p=factor_name(d.row.predicate);want=merge(d.sense_field,d.phase_field);sense,phase=models[p],models['phase']
                    raw['sense_correct']+=sense.keys[sense.raw(v)[0]]==key_field(d.sense_field)
                    raw['phase_correct']+=phase.keys[phase.raw(v)[0]]==key_field(d.phase_field)
                    a,ast=candidate(mem,p,sense.read(v));b,bst=candidate(mem,'phase',phase.read(v))
                    result=merge(a,b);known=want is not None
                    correct=known and result is not None and result.mask==want.mask and np.allclose(result.vector(),want.vector(),atol=1e-8,rtol=0.)
                    count['known' if known else 'unknown']+=1
                    count['known_correct' if correct else 'known_wrong' if known and result is not None else 'known_refused' if known else 'unknown_admit' if result is not None else 'unknown_refused']+=1
                    if d.unseen_pair:count['novel_pairs']+=1;count['novel_correct']+=bool(correct)
                    fp.write(json.dumps(dict(seed=seed,group=d.row.group,arm=arm,known=known,novel=d.unseen_pair,correct=bool(correct),sense_status=ast,phase_status=bst))+'\n')
                summaries[arm]=dict(counts=dict(count),raw=dict(raw),windows={p:m.window for p,m in models.items()},calibration={p:m.valid for p,m in models.items()})
        assert owner.digest()==anchor and clocks(c)==start
        return dict(seed=seed,runtime=runtime_package_sha256(ROOT),sources=len(data),tokens=tokens,codec_events=events,factual_authority=False,widths=[256,512],owner_unchanged=True,arms=summaries)
    finally:c.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');f.flush();print(seed,res[-1]['arms'],flush=True)
if __name__=='__main__':main()
