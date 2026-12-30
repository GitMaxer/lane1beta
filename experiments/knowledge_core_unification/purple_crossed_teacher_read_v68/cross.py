"""Bounded offline crossed W × actual teacher-read diagnostic, no runtime hooks."""
import argparse,base64,collections,gzip,hashlib,inspect,json,math,statistics
from pathlib import Path
import torch

V=50257;EOS=50256
RAW='e03d13b1a5feecb0724e1ff11f478304c9b337d37a4071d37718b3b43c28506c'
RAW_UNCOMP='d77d7f40a1cda207f19a90ac61699b89b3927ba279bd49628079fbcc7d7e1a2d'
W0='66e1d69536954b8304dd1e7ed77d3bb70473e83f3272deb4709f8577ef35c9db'
WEND='256057cc1d3505aa8ec5a75dc0ae09b4eaea12482e0d23822198b8a1e892b8fd'
NATIVE='42141f028a6162d6c3c6462a75073b1baee37d12156218cbfd930f5626614ba8'
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(x):
    return hashlib.sha256(memoryview(x.detach().cpu().contiguous().numpy()).cast('B')).hexdigest()
def file_sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def decode(r):
    b=base64.b64decode(r['b64'],validate=True)
    require(r['dtype']=='float32' and len(b)%4==0 and hashlib.sha256(b).hexdigest()==r['sha256'],'exact archived tensor bytes')
    x=torch.frombuffer(bytearray(b),dtype=torch.float32)
    require(list(x.shape)==r['shape'] and bool(torch.isfinite(x).all()),'shape and finite')
    return x
def group_key(r):
    return (tuple(r['writer']['cue_key']),r['context_identity'],r['writer']['operation'],r['phase'],r['target'],tuple(r['prefix_ids']))
def match(rows):
    groups=collections.defaultdict(list)
    require(len(rows)==48,'predeclared archive inventory48')
    owners={r['owner_initial']for r in rows};require(len(owners)==1,'one initial captured owner lineage')
    for i,r in enumerate(rows):
        require(r['scored'] and r['eventful'] and r['chemistry_phase']=='awake' and r['writer'] is not None,'only actual authorized eventful awake teacher')
        groups[group_key(r)].append(i)
    require(len(groups)==24 and all(len(g)==2 for g in groups.values()),'fixed exhaustive matched duplicate-wrapper groups')
    require(collections.Counter(rows[g[0]]['phase'] for g in groups.values())=={'ONSET':12,'STOP':12},'balanced phase inventory')
    pairs=[];mate={}
    for ids in sorted(groups.values()):
        i,j=ids;a,b=rows[i],rows[j]
        require(a['source']!=b['source'] and a['source_raw_sha']!=b['source_raw_sha'] and a['cue_occurrence']!=b['cue_occurrence'],'distinct actual literal occurrence')
        require(a['native_clock']<b['native_clock'] and a['updates_before']<b['updates_before'],'ordered observed teacher chronology')
        pairs.append((i,j));mate[i]=j;mate[j]=i
    return pairs,mate
def metrics(scores,target,early_rival):
    require(scores.shape==(V,) and bool(torch.isfinite(scores).all()) and 0<=target<V and 0<=early_rival<V and early_rival!=target,'full finite scores/rivals')
    v=scores.clone();v[target]=-torch.inf
    rival=int(v.argmax());other=v.clone();other[EOS]=-torch.inf
    oe=int(other.argmax());t=float(scores[target])
    return dict(score_sha=sha(scores),winner=int(scores.argmax()),target_rank=1+int((scores>scores[target]).sum()),target_score=t,
                global_rival=rival,nonEOS_rival=oe,global_margin=t-float(scores[rival]),nonEOS_margin=t-float(scores[oe]),
                EOS_margin=t-float(scores[EOS])if target!=EOS else None,
                fixed_early_rival=early_rival,fixed_early_rival_margin=t-float(scores[early_rival]))
def decomposition(f00,f01,f10,f11):
    if any(v is None for v in (f00,f01,f10,f11)):return None
    d=f11-f00;w=.5*((f10-f00)+(f11-f01));x=.5*((f01-f00)+(f11-f10));interaction=f11-f10-f01+f00
    require(abs(w+x-d)<1e-10*max(1.,abs(d)),'additive decomposition check')
    return dict(diagonal_change=d,W_only_at_early_read=f10-f00,read_only_at_early_W=f01-f00,W_symmetric=w,read_symmetric=x,interaction=interaction)
def first_pass(path,meta):
    require(file_sha(path)==RAW,'actual pinned complete compressed P59 raw bytes')
    h=hashlib.sha256();reads=[];n=0
    with gzip.open(path,'rb')as f:
        for line in f:
            h.update(line);r=json.loads(line);q=meta[n]
            require((r['lesson_id'],r['source'],r['position'],r['target'],r['W_before'],r['W_after'],r['owner_initial'])==
                    (q['lesson_id'],q['source'],q['position'],q['target'],q['W_before'],q['W_after'],q['owner_initial']),'exact P59 row lineage')
            require(r['read']['sha256']==q['read']['sha256'] and r['scores']['sha256']==q['scores']['sha256'] and r['writer']['error']['sha256']==q['writer']['error']['sha256'],'exact P59 tensor identity')
            reads.append(decode(r['read']));n+=1
    require(n==48 and h.hexdigest()==RAW_UNCOMP,'actual pinned complete teacher stream')
    return reads
def run(raw,initial,p59):
    from ziwago.cortex.spiking_language import _update_projector
    require(file_sha(inspect.getsourcefile(_update_projector))==NATIVE,'exact native projector source')
    a=json.loads(Path(p59).read_text());m=a['teacher_rows']
    require(a['W_replay_exact']==a['all_full_scores_exact']==48 and a['strict_gate']=='FAIL_UNLOCALIZED_POST_OWNER_DIGEST'and a['release']is False,'qualified W replay only; owner gate unresolved')
    pairs,mate=match(m);read=first_pass(raw,m);d=len(read[0])
    require(all(x.shape==(d,)for x in read)and d==516,'same actual read shape')
    require(file_sha(initial)==W0 and Path(initial).stat().st_size==d*V*4,'initial W exact')
    W=torch.from_file(str(initial),shared=False,size=d*V,dtype=torch.float32).reshape(d,V)
    cells={};n=0;paired_output=[]
    for i,j in pairs:
        early_rival=m[i]['margin']['global_rival']
        require(early_rival!=m[i]['target'],'actual rival excludes target')
        paired_output.append(dict(indices=[i,j],phase=m[i]['phase'],key=list(group_key(m[i])[:-1]),prefix_ids=m[i]['prefix_ids'],
            sources=[m[k]['source']for k in (i,j)],source_raw_sha=[m[k]['source_raw_sha']for k in(i,j)],source_occurrence=[m[k]['cue_occurrence']for k in(i,j)],
            owner_initial=m[i]['owner_initial'],W_before=[m[k]['W_before']for k in(i,j)],read_sha=[m[k]['read']['sha256']for k in(i,j)],
            clocks=[m[k]['native_clock']for k in(i,j)],teacher_step_gap=j-i,early_rival=early_rival,
            read_cosine=float(torch.nn.functional.cosine_similarity(read[i].double()[None,:],read[j].double()[None,:])),read_l2=float((read[i].double()-read[j].double()).norm()),
            read_exact=torch.equal(read[i],read[j])))
    early_of={k:i for i,j in pairs for k in (i,j)}
    with gzip.open(raw,'rb')as f:
        for line in f:
            r=json.loads(line);i=n;n+=1;j=mate[i];q=m[i];early_rival=m[early_of[i]]['margin']['global_rival']
            require(sha(W)==r['W_before'],'exact chronological pre-W replay')
            score=decode(r['scores']);diag=read[i]@W
            require(torch.equal(diag,score),'full diagonal exact score bytes')
            cross=read[j]@W
            cells[i,i]=metrics(diag,q['target'],early_rival)
            cells[i,j]=metrics(cross,q['target'],early_rival)
            require(cells[i,i]['winner']==q['margin']['winner']and cells[i,i]['global_rival']==q['margin']['global_rival'],'same actual winner/rival')
            e=decode(r['writer']['error']);want=-torch.softmax(diag,dim=0);want[q['target']]+=1
            require(torch.equal(e,want),'actual CE replay')
            actual,applied=_update_projector(W,read[i],e,r['writer']['gain'],optimizer=r['writer']['optimizer'],weight_decay=r['writer']['weight_decay'])
            require(abs(actual-r['writer']['raw_norm'])<1e-8 and abs(applied-r['writer']['actual_norm'])<1e-8 and sha(W)==r['W_after'],'exact actual post-W replay')
    require(n==48 and sha(W)==WEND and file_sha(initial)==W0,'complete exact W replay and untouched private mapping source')
    for p in paired_output:
        i,j=p['indices'];cs={'W0_read0':cells[i,i],'W0_read1':cells[i,j],'W1_read0':cells[j,i],'W1_read1':cells[j,j]}
        p['cells']=cs
        p['decomposition']={name:decomposition(*(cs[k][name] for k in ('W0_read0','W0_read1','W1_read0','W1_read1'))) for name in ('global_margin','nonEOS_margin','EOS_margin','fixed_early_rival_margin','target_score')}
    return dict(scope='offline frozen same-shape algebra, not actual crossed native physiology or learned answer',P59_audit_sha=file_sha(p59),raw_sha=RAW,initial_W_sha=W0,final_W_sha=WEND,strict_owner_gate=a['strict_gate'],release=False,
        matched_pairs=len(pairs),actual_diagonals_exact=48,crossed_full_vocab_scores=48,native_W_updates_exact=48,rows=paired_output)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('initial',type=Path);p.add_argument('audit',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    a.out.write_text(json.dumps(run(a.raw,a.initial,a.audit),indent=2,allow_nan=False)+'\n')
