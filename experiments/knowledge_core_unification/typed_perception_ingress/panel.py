"""Frozen held wrappers/explicit typed occurrences, actual public BPE, no Flat owner."""
from collections import Counter
from pathlib import Path
import dataclasses,hashlib,json,os,sys
from ingress import TypedIngress,compiler,tg,ib
from scope_benchmark import build
from test_ingress import span

NAMES=('Ána','東京','Mary "D"','not that A','«alias»','A;B','A B','اسم')
WRAPPERS=(('asserted','confirmed: BODY.','asserted_candidate_only'),('negated','not that BODY;','scope_withheld'),('quoted','«BODY»','scope_withheld'),('conditional','if BODY then','scope_withheld'),('uncertain','perhaps [BODY]','scope_withheld'),('unscoped','BODY','unknown_scope'),('malformed','if BODY','unknown_scope'),('unmatched','confirmed: BODY. ]','unknown_scope'))
VARIANTS=('identity_quantity','typed_literal_scope','typed_literal_scope_atom')

def source(binding,i,j,name,form):
    body=f'entity[id{i}] name[{name}] giver {12+i} kg warning archive route observed original context sample unit details source record'
    raw=form.replace('BODY',body).encode();identity=span(raw,name.encode(),raw.index(b'name['));role=span(raw,b'giver',identity.end);num=span(raw,str(12+i).encode(),role.end);warning=span(raw,b'warning',num.end);ctx=span(raw,b'archive',warning.end);path=span(raw,b'route',ctx.end)
    sid=f'held-{i}-{j}';o=tg.Observation(sid,0,raw,identity,(tg.AField('mass',num,0,100,'kg'),),(tg.BField('pragmatics','warning',True,warning),),role,(ctx,),(path,));p=binding.register(sid,0,f'held-group-{i}-{j}',raw);return o,p

def run():
    b=compiler.BPE(Path(os.environ['LANE_TOKENIZER']),Path(os.environ['LANE_GPT2_DIR'])/'vocab.json',Path(os.environ['LANE_GPT2_DIR'])/'merges.txt');scope=build();bind=ib.IdentityBinding();ingress=TypedIngress(bind,scope,b);summary=Counter();rows=[]
    for i,name in enumerate(NAMES):
        for j,(kind,wrapper,want)in enumerate(WRAPPERS):
            o,p=source(bind,i,j,name,wrapper);ids=b.encode(o.raw);pieces=tuple(bytes(b.mod._GPT2_BYTE_DECODER[c]for c in b.inv[t])for t in ids)
            # Both stock subsets are authored detached controls, not actual Flat stock filtering.
            sel={t for t,q in zip(ids,pieces)if len(q.decode('utf8','replace').strip(' .,!?;:\"()[]{}'))>=4}
            stocks={'sparse':(ids[0],)if ids.count(ids[0])==1 else (), 'long_piece':tuple(t for t in ids if t in sel)}
            for ctrl,stock in stocks.items():
                for variant in VARIANTS:
                    trip=[ingress.plan(o,p,ids,stock,variant=variant,mode=m)for m in ('stock','preserve','sham')]
                    orig,active,sham=trip;assert orig.chosen_ids==stock and all(not x.authority and not x.execution_permitted and x.actual_ids==ids for x in trip)
                    assert all(tuple(ids[k]for k in x.chosen_sites)==x.chosen_ids for x in trip)
                    assert len(active.added_sites)==len(sham.added_sites) and set(active.added_sites)<=set(active.protected_sites) and not set(sham.added_sites)&set(sham.protected_sites)
                    if variant=='typed_literal_scope_atom':
                        assert all(x.scope_status==want for x in active.literal_spans if x.kind!='scope_delimiter')
                        summary['atom_expected_scope']+=1
                    if active.dose_status=='qualified':summary[f'{ctrl}:{variant}:matched']+=1
                    summary[f'{ctrl}:{variant}:scope:{active.scope_status}']+=1
                    rows.append(dict(source=o.source_id,kind=kind,raw=o.raw.decode(),variant=variant,control=ctrl,source_sha=active.source_sha,source_claim_sha=active.source_claim_sha,identity_digest=active.identity_digest,stock_scope=active.raw_scope_status,scope=active.scope_status,mask=active.scope_masked_sha,atom=active.opaque_atom,actual_ids=ids,stock_sites=active.stock_sites,protected_sites=active.protected_sites,preserve_sites=active.chosen_sites,sham_sites=sham.chosen_sites,active_add=len(active.added_sites),sham_add=len(sham.added_sites),dose=active.dose_status,fields=[(v.kind,v.start,v.end,v.scope_status,v.token_ordinals)for v in active.literal_spans]))
    return dict(n_sources=len(NAMES)*len(WRAPPERS),controls=2,variants=3,arms=3,plans=len(rows)*3,summary=dict(summary),rows=rows,authority=False,execution_permitted=False)
if __name__=='__main__':
    r=run();open(sys.argv[1],'w').write(json.dumps(r,ensure_ascii=False,indent=2)+'\n');print({k:v for k,v in r.items()if k!='rows'})
