"""Detached exact native DendriticTree.step component, no organism owner or learning."""
import argparse,base64,collections,hashlib,inspect,json,math,statistics
from pathlib import Path
import torch
from ziwago.core.dendrite import DendriticTree

D=64;K=7;N=64;SEEDS=(19,37,71,103,157,251)
GAINS=(1.,4.,8.);TIMES=(4,32);MODES=('stock_raw','stock_typed','typed','deranged')
APICAL=('neutral','source_context','common_sham')
NATIVE='2ef59005ca505b76a4092f927aa0299fb65716b833dfe2ff4eadfdfbae281523'
LANES=('actual_base_projection','ordered_first_ref','ordered_second_ref','requested_role','attribute_kind','unordered_pair','observed_context_token')
FACTOR_BRANCH={'role':(3,), 'reverse':(1,2), 'attribute':(4,), 'context':(6,)}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(x):return hashlib.sha256(memoryview(x.detach().cpu().contiguous().numpy()).cast('B')).hexdigest()
def decode(r):
    b=base64.b64decode(r['b64'],validate=True)
    need(r['shape']==[D]and r['dtype']=='float32'and len(b)==4*D and hashlib.sha256(b).hexdigest()==r['raw_sha'],'exact source-only vector')
    x=torch.frombuffer(bytearray(b),dtype=torch.float32);need(bool(torch.isfinite(x).all()) and float(x.norm())>0,'finite positive source norm')
    return x
def hash_unit(label,width):
    # Fixed independent deterministic feature code, source-only. Not learned embeddings.
    h=hashlib.shake_256(json.dumps(label,sort_keys=True,separators=(',',':')).encode()).digest((width+7)//8)
    x=torch.tensor([1. if h[i//8]&(1<<(i%8))else -1. for i in range(width)],dtype=torch.float32)
    return x/x.norm()
def typed_input(row,base,counts):
    n=counts[0];g=torch.Generator().manual_seed(30719+n)
    q=base@torch.randn(D,n,generator=g)/D**.5
    need(float(q.norm())>0,'nondegenerate fixed base projection')
    facts=[('first',row['pair'][0]),('second',row['pair'][1]),('role',row['role']),('attribute',row['attribute']),
           ('pair',sorted(row['pair'])),('context',row['context_token'])]
    x=torch.cat([q/q.norm()]+[hash_unit(v,k)for v,k in zip(facts,counts[1:])])
    x=x*(base.norm()/x.norm());need(len(x)==D and torch.allclose(x.norm(),base.norm(),atol=2e-7),'matched actual base norm')
    return x
def masked(tree,mode):
    counts=torch.bincount(tree.mask,minlength=K);need(bool((counts>0).all()),'predeclared seed nonempty branches')
    typ=torch.repeat_interleave(torch.arange(K),counts)
    if mode=='typed':dst=typ
    elif mode=='deranged':
        dst=typ.roll(int(counts.max()))
        need(bool((typ!=dst).all()),'deranged typed assignment')
    else:return counts.tolist()
    old=tree.mask.clone();w=tree.w_syn.clone()
    moved=torch.zeros_like(w)
    for k in range(K):
        moved[k,dst==k]=w[k,old==k]
        need(torch.equal(moved[k,dst==k],w[k,old==k]),'exact branch weight multiset and order')
    need(torch.equal(torch.bincount(dst,minlength=K),counts),'exact native fan-in matching')
    tree.mask=dst;tree.w_syn=moved
    return counts.tolist()
def key(row):
    return (tuple(row['pair']),row['role'],row['attribute'],row['context_token'])
def pairsets(rows):
    by={key(r):i for i,r in enumerate(rows)};need(len(by)==len(rows)==32,'complete unique source factorial')
    out={k:[]for k in FACTOR_BRANCH}
    for i,r in enumerate(rows):
        p,role,a,c=key(r)
        alters={'role':(p,'sender'if role=='recipient'else'recipient',a,c),
            'reverse':(p[::-1],role,a,c),'attribute':(p,role,'symbol'if a=='color'else'color',c),
            'context':(p,role,a,41035 if c==12258 else 12258)}
        for name,k in alters.items():
            j=by[k]
            if i<j:out[name].append((i,j))
    need(all(len(v)==16 for v in out.values()),'fixed 16 source pairs/factor')
    return out
def apical(row,mode):
    if mode=='neutral':return torch.full((N,),-70.)
    label=('source_role_context',row['role'],row['context_token'])if mode=='source_context'else('source_independent_common',)
    seed=int.from_bytes(hashlib.sha256(json.dumps(label).encode()).digest()[:8],'little')%(2**63)
    perm=torch.randperm(N,generator=torch.Generator().manual_seed(seed));v=torch.full((N,),-85.)
    v[perm[:N//2]]=-55.
    return v
def pair_stats(x,pairs,branch):
    xf=x.double().reshape(len(x),-1)
    z=[(i,j)for i,j in pairs];ii=torch.tensor([i for i,j in z]);jj=torch.tensor([j for i,j in z])
    delta=xf[ii]-xf[jj];num=delta.norm(dim=1);den=(xf[ii].square().sum(1)+xf[jj].square().sum(1)).sqrt()
    rel=torch.where(den>0,num/den,torch.zeros_like(num))
    exact=int((num==0).sum())
    r={'pairs':len(z),'exact_aliases':exact,'median_relative_distance':float(rel.median()),'mean_relative_distance':float(rel.mean()),'median_L2':float(num.median())}
    if branch:
        # x last axis is actual physical branch, sum pair squared deltas across neurons.
        dd=(x[ii].double()-x[jj].double()).reshape(len(z),-1,K).square().sum((0,1))
        total=float(dd.sum())
        r['branch_difference_fraction']=[float(v)/total if total else 0. for v in dd]
    return r
def snapshot(tree,x,raw,casc,soma,pairs,record_sample):
    stages={'prebranch':(raw,True),'cascade':(casc,True),'branch_v_dynamic':(tree.branch_v+70.,True),
            'plateau_on':(tree._last_on,True),'plateau_duration':(tree.plateau,True),'branch_drive':(tree._last_branch_act,True),'somatic_conductance':(soma,False)}
    out={'stages':{},'plateau_fraction':float(tree._last_on.mean()),'soma_saturated_fraction':float((soma>=7.99).float().mean()),
         'soma_mean':float(soma.mean()),'raw_sha':sha(raw),'branch_v_sha':sha(tree.branch_v),'plateau_sha':sha(tree.plateau),'drive_sha':sha(tree._last_branch_act),'soma_sha':sha(soma)}
    for stage,(value,branch)in stages.items():
        out['stages'][stage]={}
        for name,ids in pairs.items():
            m=pair_stats(value,ids,branch)
            if branch:m['intended_branch_fraction']=sum(m['branch_difference_fraction'][k] for k in FACTOR_BRANCH[name])
            out['stages'][stage][name]=m
    if record_sample:
        out['sample_first_source']=dict(prebranch=raw[0].tolist(),cascade=casc[0].tolist(),branch_v_neuron0=tree.branch_v[0,0].tolist(),
            plateau_neuron_counts=tree._last_on[0].sum(0).tolist(),plateau_duration_neuron0=tree.plateau[0,0].tolist(),branch_drive_neuron_mean=tree._last_branch_act[0].mean(0).tolist(),soma=soma[0].tolist())
    return out
def experiment(panel):
    need(hashlib.sha256(Path(inspect.getsourcefile(DendriticTree)).read_bytes()).hexdigest()==NATIVE,'exact native dendritic component')
    rows=panel['rows'];pairs=pairsets(rows);base=torch.stack([decode(r['base'])for r in rows]);results=[]
    for seed in SEEDS:
        canonical=DendriticTree(N,D,n_branch=K,seed=seed);counts=torch.bincount(canonical.mask,minlength=K).tolist()
        xx=torch.stack([typed_input(r,x,counts)for r,x in zip(rows,base)])
        baseline_signature=[sha(canonical.alpha),sha(canonical.w_branch_cascade),sha(canonical.w_apical_gate)]
        for mode in MODES:
            for gate in APICAL:
                ap=torch.stack([apical(r,gate)for r in rows])
                if gate!='neutral':need(bool(((ap==-85.).sum(1)==N//2).all() and ((ap==-55.).sum(1)==N//2).all()),'matched source-vs-common apical sign count and dose')
                for gain in GAINS:
                    tree=DendriticTree(N,D,n_branch=K,seed=seed)
                    need(masked(tree,mode)==counts,'same native fan-in')
                    need([sha(tree.alpha),sha(tree.w_branch_cascade),sha(tree.w_apical_gate)]==baseline_signature,'same other native parameters')
                    active_norms=[float(tree.w_syn[k].norm())for k in range(K)]
                    need(all(abs(v-float(canonical.w_syn[k].norm()))<1e-6 for k,v in enumerate(active_norms)),'same branch weight norms')
                    x=(base if mode=='stock_raw'else xx)*gain
                    tree.strict_event_integrity=True;tree.reset_state(len(rows))
                    # Raw projection reconstructed by exact existing equation, not a separately observed x_ff.
                    raw=x@(tree.w_syn*(torch.arange(K)[:,None]==tree.mask[None,:]).float()).t()
                    casc=torch.tanh(raw)@tree.w_branch_cascade.t()
                    wsha=sha(tree.w_syn);old_soma=torch.zeros(len(rows),N);snaps={}
                    for tick in range(1,max(TIMES)+1):
                        receipt=[];soma=tree.step(x,old_soma,apical_potential=ap,dt=1.,plateau_receipt=receipt)
                        need(len(receipt)==1 and torch.equal(receipt[0],tree._last_on.bool()),'native exact plateau receipt')
                        if tick in TIMES:
                            snaps[str(tick)]=snapshot(tree,x,raw,casc,soma,pairs,seed==SEEDS[0]and gain==1. and gate=='source_context')
                    need(sha(tree.w_syn)==wsha and [sha(tree.alpha),sha(tree.w_branch_cascade),sha(tree.w_apical_gate)]==baseline_signature,'no learning/parameter mutation')
                    results.append(dict(seed=seed,layout=mode,apical=gate,gain=gain,fan_in=counts,branch_weight_norm=active_norms,
                        input_sha=sha(x),apical_sha=sha(ap),mask_sha=sha(tree.mask),W_sha=wsha,snapshots=snaps))
    return dict(scope='actual DendriticTree.step detached component; reconstructed typed source lanes not observed CorticalColumn x_ff, no biological/native language efficacy',
        seeds=list(SEEDS),D=D,K=K,N=N,lanes=list(LANES),actual_source_cases=len(rows),factor_pair_counts={k:len(v)for k,v in pairs.items()},
        gains=list(GAINS),ticks=list(TIMES),runs=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('sources',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);a.out.write_text(json.dumps(experiment(json.loads(a.sources.read_text())),indent=2,allow_nan=False)+'\n')
