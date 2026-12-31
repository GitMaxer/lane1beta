import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_morph_proposals_p172.morph import rules,rank,decide,Proposal
from .condition import Model
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import segments
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt,input_pin
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10811,10813)
DOMAINS={'contact':' by phone.','physical':' in a workshop.','record':' in a ledger.'}
FIT=(('walk','walked','walking','walks'),('jump','jumped','jumping','jumps'),('talk','talked','talking','talks'),('clean','cleaned','cleaning','cleans'),('move','moved','moving','moves'),('love','loved','loving','loves'),('carry','carried','carrying','carries'),('study','studied','studying','studies'),('stop','stopped','stopping','stops'),('drop','dropped','dropping','drops'),('plan','planned','planning','plans'),('trim','trimmed','trimming','trims'),('open','opened','opening','opens'))
CAL=(('contact','help','helped','helping','helps'),('physical','paint','painted','painting','paints'),('record','copy','copied','copying','copies'),('record','save','saved','saving','saves'))
TEST=(('contact','phone','phoned','phoning','phones'),('contact','text','texted','texting','texts'),('physical','clamp','clamped','clamping','clamps'),('physical','hop','hopped','hopping','hops'),('record','archive','archived','archiving','archives'),('record','classify','classified','classifying','classifies'),('record','scan','scanned','scanning','scans'),('record','record','recorded','recording','records'))
NEG_CAL=(('contact','helper'),('physical','paintings'),('record','copyist'),('record','saver'),('contact','painted'),('record','helped'),('physical','not painted'),('record','saves now'))
NEG_TEST=(('contact','phoner'),('contact','textbook'),('contact','phoneed'),('contact','textped'),('physical','hoping'),('physical','clampied'),('physical','hopper'),('record','archiveed'),('record','classifyed'),('record','scaned'),('record','recordping'),('contact','archived'),('physical','phoned'),('record','hopping'),('record','unrecorded'),('record','not recorded'),('record','recording.'),('physical','hop-hop'),('contact','phones now'),('physical','clamps now'),('record','classifier'),('record','scanner'),('record','archive file'),('contact','phonied'))
def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));pairs=[];seen=set()
    def observed(stem,domain,a,b):
        text,v,sp,h=capture(core,a,b,stem,DOMAINS[domain]);r=ContextReceipt.from_observation('plain',h,v,sp);assert h==sha256(text.encode()).hexdigest() and r.view_sha==input_pin(v,sp);assert text==f'{a} {stem} {b}{DOMAINS[domain]}'
        # Raw lexical bytes tied to complete observed source, native BPE view independently receipt-bound.
        assert len(segments(v,sp)[1])>0
        return stem,h,r,v,sp
    for i,row in enumerate(FIT):
        stem,*forms=row
        for j,form in enumerate(forms):
            a=observed(stem,'record','Mara','Ellis');b=observed(form,'record','Niko','Jules');pairs.append((stem,form,(a[1],b[1])));seen.update((a[1],b[1]))
    R=rules(pairs);stems={d:tuple(x[1] for x in CAL+TEST if x[0]==d) for d in DOMAINS}
    # Each known base collected from distinct actual source witnesses, independent of holding inflected form.
    for d,word,*_ in CAL+TEST:
        a=observed(word,d,'Zara','Otto');b=observed(word,d,'Ari','Cora');assert a[1]!=b[1] and a[1] not in seen and b[1] not in seen;seen.update((a[1],b[1]))
    def panel(data,negative,a,b):
        out=[]
        for d,stem,*forms in data:
            for f in forms:
                x=observed(f,d,a,b);assert x[1] not in seen;out.append((d,f,stem,x[1]))
        for d,f in negative:
            x=observed(f,d,a,b);assert x[1] not in seen;out.append((d,f,None,x[1]))
        return out
    cal=panel(CAL,NEG_CAL,'Selena','Lucian');test=panel(TEST,NEG_TEST,'Maximilian','Annalise')
    modes=('rule','conditioned');out={};model=Model(tuple((x[0],x[1:]) for x in FIT))
    for mode in modes:
        if mode=='conditioned':
            c=[model.propose(x[1],stems[x[0]]) for x in cal];q=[model.propose(x[1],stems[x[0]]) for x in test]
        else:
            c=[decide(rank(x[1],stems[x[0]],'rule',seed,R),1.,.001) for x in cal];q=[decide(rank(x[1],stems[x[0]],'rule',seed,R),1.,.001) for x in test]
        chosen=(sum(y.stem==x[2] and x[2] is not None for x,y in zip(cal,c)),1.,.001);th,g=chosen[1:];pos=sum(x[2] is not None for x in test);neg=len(test)-pos;correct=sum(y.stem==x[2] and x[2] is not None for x,y in zip(test,q));wrong=sum(y.status=='hypothesis_only' and x[2] is not None and y.stem!=x[2] for x,y in zip(test,q));false=sum(y.status=='hypothesis_only' and x[2] is None for x,y in zip(test,q));assert all(not y.fact_authority and not y.execution_permitted for y in q)
        out[mode]=dict(cal_correct=chosen[0],threshold=th,gap=g,positive=pos,negative=neg,correct=correct,wrong=wrong,false_accept=false,rows=[dict(domain=x[0],surface=x[1],expected=x[2],source_sha=x[3],status=y.status,stem=y.stem,score=y.score) for x,y in zip(test,q)],gate=correct>=.8*pos and wrong==false==0)
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,rules=R,results=out,all_proposals_untrusted=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P173_conditioned_morph',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
