"""Read-only, train/cal group-wise audit of exact archived physical reads."""
import argparse,base64,gzip,hashlib,importlib.util,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
from typed_credit_basis import LiteralFactor,NativeReadWitness,TypedCreditBasis,Span,null

def sha(b):return hashlib.sha256(b).hexdigest()
def decode(d):
    b=base64.b64decode(d['b64'],validate=True); assert sha(b)==d['sha256'] and d['dtype']=='float32'
    return np.frombuffer(b,dtype='<f4').reshape(d['shape'])
def readpanel(p,raw):
    query=[e for e in p['events'] if e['stage']=='raw_query']; assert len(query)==1 and query[0]['prompt'].encode()==raw; assert decode(query[0]['vector']).shape==(64,)
    dec=[e for e in p['events'] if e['stage']=='decoder_component' and e['pos']==0]
    ranks=[r for r in p['ranks'] if r['position']==0]
    if not dec or not ranks:return None
    assert len(dec)==len(ranks)==1
    x=decode(dec[0]['read']); assert x.shape==(516,) and np.isfinite(x).all()
    r=ranks[0]; b=base64.b64decode(r['score_f32_b64'],validate=True); assert sha(b)==r['score_f32_sha256']; s=np.frombuffer(b,dtype='<f4')
    assert s.shape==(50257,) and np.isfinite(s).all() and r['full_vocabulary_count']==len(s)
    assert r['native_linear_max_abs_error']<=2e-6
    assert type(r['eventful']) is bool
    if r['eventful']: assert int(np.argmax(s))==r['winner']
    return x,r['eventful']
def span(s):return Span(s.start,s.end)
def factors(raw,decl,parser=None):
    if parser is None:
        ids=tuple(Span(o['start'],o['end']) for o in sorted(decl['occurrences'],key=lambda o:o['start']))
        for s,o in zip(ids,sorted(decl['occurrences'],key=lambda o:o['start'])):assert s.text(raw)==o['literal']
        q=Span(raw.index(b'. ')+2,len(raw)); other=[]
        masks=ids+(q,)
    else:
        f=parser.parse(raw); assert f is not None
        participants=sorted(f.participants,key=lambda p:p.identity.start)
        ids=tuple(span(p.identity)for p in participants); q=span(f.question)
        a=tuple(span(p.measurement)for p in participants)
        b=tuple(span(z)for p in participants for z in (p.kind,p.texture))
        ctx=span(f.situation)
        other=[LiteralFactor('quantitative',a,'unordered'),LiteralFactor('categorical',b,'unordered'),LiteralFactor('context',(ctx,))]
        masks=ids+(q,ctx)+a+b
    return tuple([LiteralFactor('identity_set',ids,'unordered'),LiteralFactor('identity_order',ids,'rank_order'),LiteralFactor('query_literal',(q,)),LiteralFactor('body_template',masks,'masked')]+other)
def audit(path,tag,kind,parser=None):
    file_sha=sha(path.read_bytes()); start=None; panels=[]; terminal=None; count=0; rawhash=hashlib.sha256()
    for line in gzip.open(path,'rb'):
        rawhash.update(line); count+=1; r=json.loads(line)
        if r['stage']=='start':start=r
        elif r['stage']=='panel' and r['tag']==tag:panels.append(r)
        elif r['stage']=='terminal':terminal=r
    if kind=='hmce':assert terminal['status']=='MECHANICAL_COMPLETE'; ds={d['source']:d for d in start['sources']}
    else:ds={d['source_id']:d for d in start['source_declaration']}
    results={}
    for mode in sorted({p['mode']for p in panels}):
        rows=[]; unavailable=[]
        for p in (p for p in panels if p['mode']==mode):
            d=ds[p['key']]; raw=d.get('raw',d.get('prompt')).encode()
            assert sha(raw)==d.get('raw_sha',d.get('raw_sha256'))
            fs=factors(raw,d,parser); group=fs[0].value(raw)
            xr=readpanel(p,raw)
            if xr is None:unavailable.append(p['key']);continue
            rows.append((p,d,raw,fs,group,*xr))
        groups=sorted({g for p,d,raw,fs,g,x,eventful in rows if p['split']=='train'}); hg={g for p,d,raw,fs,g,x,eventful in rows if p['split']=='heldout'}
        assert not set(groups)&hg
        basis=TypedCreditBasis(seed=start['seed']); held=[]; witnesses=[]
        for p,d,raw,fs,g,x,eventful in rows:
            split='heldout' if p['split']=='heldout' else ('fit' if g==groups[0] else 'cal')
            w=NativeReadWitness.from_array(p['key'],d.get('revision',0),raw,0,split,fs,'identity_set',x,eventful,'archived_native',f'{kind}-{start["seed"]}-{mode}-{tag}')
            witnesses.append({'source':p['key'],'split':split,'receipt_sha':w.receipt_sha(),'read_sha':w.read_sha,'group':g,'eventful':eventful,'norm':float(np.linalg.norm(x))})
            if split=='heldout':held.append(w)
            else:basis.observe(w)
        result=basis.fit(); diagnostics={}; abstain=Counter()
        for fac,f in basis._fit.items():
            held_ds=[]
            for w in held:
                for m in ['selective','norm_sham','direction_sham']:
                    c=basis.propose(w,fac,m); abstain[f'{fac}:{m}:{c.status}']+=1
                x=w.read.astype(float); n=np.linalg.norm(x)
                residual=null(x.reshape(1,-1),f.nuisance)[0]
                held_ds.append({'source':w.source_id,'norm':float(n),'nuisance_null_ratio':float(np.linalg.norm(residual)/max(n,1e-12)),'factor_capture_ratio':float(np.linalg.norm(f.q.T@residual)/max(n,1e-12))})
            diagnostics[fac]=held_ds
        results[mode]=dict(summary=result,witnesses=witnesses,unavailable=unavailable,held_group_count=len(hg),held_diagnostics=diagnostics,proposal_status=dict(abstain))
    return dict(file=str(path.name),compressed_sha256=file_sha,raw_sha256=rawhash.hexdigest(),line_count=count,tag=tag,terminal_status=terminal.get('status')if terminal else None,results=results)
def main():
    a=argparse.ArgumentParser();a.add_argument('--repo',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args()
    base=args.repo/'experiments/knowledge_core_unification'
    parserfile=base/'blue_hmce_native/source_panel.py';spec=importlib.util.spec_from_file_location('pinned_source_panel',parserfile);parser=importlib.util.module_from_spec(spec);sys.modules[spec.name]=parser;spec.loader.exec_module(parser)
    out={'scope':'detached archived physical read audit; zero native updates or steering','parser_sha':sha(parserfile.read_bytes()),'blue06':audit(base/'blue06_phase_native/results/3151.part-000.jsonl.gz','post-A','blue06'),'hmce':audit(base/'blue_hmce_native/results/mechanical_3371.part-000.jsonl.gz','post-first','hmce',parser)}
    args.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for panel in ['blue06','hmce']:
        for mode,r in out[panel]['results'].items():
            print(panel,mode,len(r['witnesses']),r['unavailable'])
            for fac,f in r['summary']['factors'].items(): print(fac,f['rank'],f['fit_groups'],f['cal_groups'],f['cal_capture'],f['sham_capture'],f['qualified'],f['reasons'])
if __name__=='__main__':main()
