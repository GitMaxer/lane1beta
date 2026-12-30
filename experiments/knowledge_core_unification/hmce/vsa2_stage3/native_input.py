"""Read-only native CPU input qualification. No D1–D7/MESH/decoder hooks,
training or generation. True original GPT2 and stock sensory computation.
Controlled role-reversal transfer tests use native observation vectors; they
are not spike dynamics and do not write factual HKB state.
"""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from .corpus import rows
from .producer import fit,metrics,normalized
from .distributed import learn_theta,Memory,Witness,unit,hashparts
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
ROOT=Path(__file__).resolve().parents[4]
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
        'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
MODES=('stock64','repeat256','ordered256','scrambled256')

def extract(core,text):
    ids=core.encode_text(text)
    stock=core.compute_stimulus_vec64(ids).detach().float().cpu().numpy()
    report=core.last_temporal_report
    if report["mode"]!="normal" or not np.isfinite(stock).all():raise RuntimeError("native input receipt")
    v=np.stack([core.get_vec64(i).detach().float().cpu().numpy() for i in ids])
    def ordered(a):
        n=len(a);rel=np.linspace(-1,1,n)
        signed=np.mean(rel[:,None]*a,axis=0)
        first=np.mean(a[:max(1,n//2)],axis=0)
        transition=np.mean(a[:-1]*np.roll(a[1:],7,axis=1),axis=0) if n>1 else np.zeros(64)
        return np.concatenate([normalized(stock),normalized(signed),normalized(first),normalized(transition)])/2.
    order=np.random.default_rng(int(sha256(text.encode()).hexdigest()[:16],16)).permutation(len(v))
    return {'stock64':normalized(stock),'repeat256':np.tile(normalized(stock),4)/2.,
            'ordered256':ordered(v),'scrambled256':ordered(v[order])},len(ids),int(report['event_count'])

def clocks(core):
    return dict(chemistry=int(core.chemistry.tick),cortex=int(core.moe_cortex.global_clock_tick))

def role_probe(core,seed,fp):
    """Learn a cross-coordinate role transform on actual source/target TEXT
    pairs. New names held out, same syntax. No inference answers in cue.
    Both widths receive the SAME 256 source features, not independent data.
    """
    names=("Ari Emil Milo Noa Ira Omar Mina Jules Lena Vera Nils Ilya Ada Hana Dara Miro Bo Niko Zoe Eli Rui Tara Lio Sara "
           "Anne Jean Max Leo Flo Eva Uma Vik Jan Bea Finn Nell Ivo Adae Carlo Minae").split()
    partners=("Chad Dawn Paul Tess Ruth Mark Lois Mary Earl Iris Joel Kate Sean Vina Theo Jill Otto Hope Cora Gabe "
              "Rose Phil Neil Nina Troy Rene Jade Hugo Edna Ilan Kira Olga Ulla Verae Lyle Sia Rolf Maud Wynn Musa").split()
    out=[]
    samples=[]
    for i,(a,b) in enumerate(zip(names,partners)):
        x=f'{a} handed the message to {b}.'
        y=f'{b} handed the message to {a}.'
        f,_,_=extract(core,x);g,_,_=extract(core,y)
        samples.append((f'role-group-{i}',f['ordered256'],g['ordered256'],x,y))
    for width in (256,512):
        rng=np.random.default_rng(seed+width+99)
        proj=rng.normal(size=(256,width//2))
        def hv(x):return unit(np.exp(1j*(normalized(x)@proj)))
        pairs=[(g,hv(x),hv(y)) for g,x,y,_,_ in samples]
        theta=learn_theta(width,('transfer',),('swap',),{'swap':pairs[:20]},seed)
        m=Memory(theta)
        for group,x,y in pairs[20:28]:
            assert m.acquire(Witness('transfer','swap',group,group,x,y))
        # Unqualified raw phase is evaluated as a diagnostic only, never
        # promoted when group coherence fails.
        p=theta.perm('swap');phase=unit(np.mean([y*x[p].conj() for _,x,y in pairs[20:28]],axis=0))
        rng.shuffle(pairs_sham:=list(pairs[20:28]))
        sham=unit(np.mean([pair[2]*x[p].conj() for (_,x,_),pair in zip(pairs[20:28],pairs_sham)],axis=0))
        raw=[];identity=[];scrambled=[];accepted=0;correct=0
        for group,x,y in pairs[28:]:
            r=m.read(x,'transfer','swap')
            e=lambda a:float(np.mean(abs(a-y)**2))
            raw.append(e(unit(x[p]*phase)));identity.append(e(x));scrambled.append(e(unit(x[p]*sham)))
            accepted+=r.inferred is not None
            correct+=r.inferred is not None and e(r.inferred)<.10
            fp.write(json.dumps(dict(stage='native_role_held',seed=seed,width=width,group=group,status=r.status,
                coherence=r.coherence,error_raw=raw[-1],error_identity=identity[-1],error_sham=scrambled[-1],
                factual=bool(r.factual_mask.any()),theta_pin=theta.pin,memory_pin=m.pin),allow_nan=False)+'\n')
        out.append(dict(width=width,fit_groups=20,memory_groups=8,held_groups=len(raw),accepted=int(accepted),
                        correct=int(correct),raw_mse=float(np.mean(raw)),identity_mse=float(np.mean(identity)),
                        shuffled_pair_mse=float(np.mean(scrambled)),coherence=m.operator('transfer','swap')[1],
                        memory_bytes=len(m.payload()),theta_pin=theta.pin,source_rank=int(np.linalg.matrix_rank(np.stack([v for _,v,_,_,_ in samples])))))
    return out

def run(seed,fp):
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    if any(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()!=h for p,h in ASSETS.items()):raise RuntimeError('BPE asset mismatch')
    core=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        # Exact native owner + complete BPE; no branch binding activated.
        if set(core._id_to_token_raw)!=set(range(50257)):raise RuntimeError('full BPE unavailable')
        if core.temporal_mode!='normal':raise RuntimeError('native normal temporal path required')
        start=clocks(core);t=time.monotonic();rr=list(rows());feats={k:[] for k in MODES};tok=events=0
        for j,r in enumerate(rr):
            f,n,e=extract(core,r['text']);tok+=n;events+=e
            for k in MODES:feats[k].append(f[k])
            if j%256==0:print(seed,'native inputs',j,'/',len(rr),flush=True)
        assert len(set(r['text'] for r in rr))==len(rr)
        sets={s:np.array([r['split']==s for r in rr]) for s in ('fit','cal','held')}
        for a,b in (('fit','cal'),('fit','held'),('cal','held')):
            assert not ({r['group'] for r,k in zip(rr,sets[a]) if k}&{r['group'] for r,k in zip(rr,sets[b]) if k})
        y=np.array([r['axis']*4+r['state'] if r['axis']>=0 else -1 for r in rr])
        groups=np.array([r['group'] for r in rr]);out={}
        for k in MODES:
            x=np.stack(feats[k]);p=fit(x[sets['fit']],y[sets['fit']],groups[sets['fit']],x[sets['cal']],y[sets['cal']])
            out[k]=dict(model_pin=p.pin,threshold=p.threshold,weight_bytes=p.weights.nbytes,feature_rank=int(np.linalg.matrix_rank(x[sets['fit']])),
                        calibration=metrics(p,x[sets['cal']],y[sets['cal']]),held=metrics(p,x[sets['held']],y[sets['held']]))
            for i in np.flatnonzero(sets['held']):
                r=rr[i];proposal=p.propose(x[i])
                fp.write(json.dumps(dict(stage='native_held',seed=seed,arm=k,id=r['id'],group=r['group'],expected_axis=r['axis'],
                    expected_state=r['state'],source_sha=sha256(r['text'].encode()).hexdigest(),proposal=proposal),allow_nan=False)+'\n')
            print(seed,k,out[k]['held'],flush=True)
        role=role_probe(core,seed,fp)
        return dict(seed=seed,device='cpu',runtime=runtime_package_sha256(ROOT),bpe=ASSETS,torch=torch.__version__,fit_axes=64,
            fit_groups=128,cal_groups=64,held_groups=64,fit_n=int(sets['fit'].sum()),cal_n=int(sets['cal'].sum()),held_n=int(sets['held'].sum()),
            authored_token_observations=tok,encoded_temporal_codec_events=events,clocks_before=start,clocks_after=clocks(core),
            results=out,role_probe=role,seconds=time.monotonic()-t,old_hooks_activated=False,physical_learning=False)
    finally:core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);a=p.parse_args()
    res=[]
    with a.raw.open('x') as fp:
        for seed in a.seeds:
            res.append(run(seed,fp));fp.flush()
            a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
