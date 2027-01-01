import argparse,collections,dataclasses,hashlib,importlib.util,json,itertools
from pathlib import Path
import torch
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state
from ziwago.core.sdr import CompositionalVSABPEEncoder
from registration import *
from reader import ReadLease
from edge_index import EdgeIndex,Schema,Cue
from path import Edge,Query,matches,Signatures

def imported(path,tag):
    spec=importlib.util.spec_from_file_location(tag,path/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def source(tag,e):
    raw=f'{e.start} {e.relation} {e.end}.'.encode()
    a=raw.index(e.start.encode());b=raw.rindex(e.end.encode())
    rs=(LiteralOccurrence(e.world,tag,0,tag+':from',raw,a,a+len(e.start.encode()),'FROM','person',e.start),
        LiteralOccurrence(e.world,tag,0,tag+':to',raw,b,b+len(e.end.encode()),'TO','person',e.end))
    return rs

def query_receipts(tag,q):
    mid='' if q.middle is None else ' via '+q.middle
    raw=f'{q.start} {q.first} then {q.second}{mid} to {q.end}?'.encode()
    terms=[('START',q.start,0)]
    if q.middle is not None:terms.append(('MID',q.middle,raw.index((' via '+q.middle).encode())+5))
    terms.append(('END',q.end,raw.rindex(q.end.encode())))
    return tuple(LiteralOccurrence(q.world,tag,0,tag+':'+role,raw,pos,pos+len(value.encode()),role,'person',value) for role,value,pos in terms)

def fixture(labels):
    A,B,C,D,E,F,X,Y,I,J,K,R,S,T,U=labels
    # Positive observed edges, independent conflicting evidence, and unknown/refuted.
    specs=[(Edge('alpha','day','routes',A,B),'positive'),(Edge('alpha','day','feeds',B,C),'positive'),
           (Edge('alpha','day','routes',A,D),'positive'),(Edge('alpha','day','feeds',D,C),'positive'),
           (Edge('alpha','day','routes',A,E),'positive'),(Edge('alpha','day','feeds',E,F),'negative'),
           (Edge('alpha','day','routes',A,F),'positive'),(Edge('alpha','day','feeds',F,C),'unknown'),
           (Edge('beta','day','routes',X,B),'positive'),(Edge('beta','day','feeds',B,Y),'positive'),
           (Edge('alpha','day','routes',I,J),'positive'),(Edge('alpha','day','routes',I,J),'negative'),
           (Edge('alpha','day','feeds',J,K),'positive'),
           (Edge('alpha','day','primary',R,S),'positive'),(Edge('alpha','day','primary',R,T),'positive'),
           (Edge('alpha','day','feeds',S,U),'positive'),
           (Edge('alpha','night','routes',A,B),'positive'),
           (Edge('alpha','day','routes',C,B),'positive')]
    qs=[('ambiguous',Query('alpha','day',A,'routes','feeds',C)),
        ('via_B',Query('alpha','day',A,'routes','feeds',C,B)),('via_D',Query('alpha','day',A,'routes','feeds',C,D)),
        ('wrong_middle',Query('alpha','day',A,'routes','feeds',C,F)),
        ('reverse_endpoint',Query('alpha','day',C,'routes','feeds',A)),
        ('reverse_relations',Query('alpha','day',A,'feeds','routes',C)),
        ('negative_edge',Query('alpha','day',A,'routes','feeds',F,E)),
        ('cross_world',Query('beta','day',X,'routes','feeds',C,B)),
        ('beta_valid',Query('beta','day',X,'routes','feeds',Y,B)),
        ('conflicting_edge',Query('alpha','day',I,'routes','feeds',K,J)),
        ('functional_conflict',Query('alpha','day',R,'primary','feeds',U,S)),
        ('context_mix',Query('alpha','night',A,'routes','feeds',C,B)),
        ('unknown_endpoint',Query('alpha','day',A,'routes','feeds',X)),
        ('no_source',Query('alpha','day',A,'routes','feeds',C,B))]
    return specs,qs

def clean_oracle(graph,reg):
    # independent source testimony scan; not EdgeIndex buckets or VSA output.
    current=[(e,status) for e,status,rs in graph if all(reg.current(r) for r in rs)]
    positive={e for e,status in current if status=='positive'}
    negative={e for e,status in current if status=='negative'}
    clean=set()
    for e in positive:
        conflict=e in negative or (e.relation=='primary' and any(x!=e and (x.world,x.context,x.relation,x.start)==(e.world,e.context,e.relation,e.start) for x in positive))
        if not conflict:clean.add(e)
    # Exact composition no inferred new graph edge.
    return clean
def graph_oracle(graph,reg,q):
    clean=clean_oracle(graph,reg)
    return {(a,b) for a in clean for b in clean if matches((a,b),q)}

def run(p58_path,assets):
    p58=imported(p58_path,'p58_fixture')
    req(p58.file_sha(p58_path/'registration.py')=='8a570619499c46dd51919deed492e34fe739212601104026461fb5affb011f41','P58 source verifier pin')
    req(p58.file_sha(p58_path/'run.py')=='4330e008663fe2e0e883e37c304c9f0cd832ee02cda11120db60c072c5705f1c','P58 component fixture pin')
    import edge_index,pilot_scope,reader,writer,ziwago.cognition.language.parts.banks as bmod,ziwago.cognition.language.parts.readout_math as mmod,ziwago.core.sdr as smod,ziwago.app.tokenizer as tokmod
    pins={edge_index.__file__:'3fc38ef4e0339efee13ca0cb77f7aa1da76130b07bdf2f863699c50fcce3b76b',
          pilot_scope.__file__:'cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa',
          reader.__file__:'b2f583fca1f8ee7a9534fdef4378abbb04c83b6eb64e343ddd3c60b899b3ee40',
          writer.__file__:'b34c45b2717f3723c4d3f472a3db359049a4b81261a31c88ff46a2254270015f',
          bmod.__file__:'dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294',
          mmod.__file__:'a86fb528024119647bea157e0e82fe528cfafe908f83b40f8b4072555c13205f',
          smod.__file__:'d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b',
          tokmod.__file__:'5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137',
          assets/'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
          assets/'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
    req(all(p58.file_sha(p)==h for p,h in pins.items()),'pinned source/assets')
    torch.set_num_threads(1);_init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'));tok=Tokenizer(*_worker_bpe_state())
    groups=[(71,('Mia','Ada','Nora','Liam','Eve','Ivy','Owen','Leo','Boris','Nina','Hugo','Tara','Rita','Vera','Ivan')),
            (137,('Olga','Pavel','Serge','Tomas','Irina','Zoya','Max','Anna','Yuri','Lena','Nadia','Marta','Ilya','Kira','Roman'))]
    c=collections.Counter();records=[]
    for seed,labels in groups:
        enc=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
        specs,queries=fixture(labels);reg=Registry();owner=p58.init_bank();scope=PilotScope(owner,reg,capacity=64)
        schemas={r:Schema(r,('FROM','TO'),0,('context',),(0,),'functional' if r=='primary' else 'multi') for r in ('routes','feeds','primary')}
        graph=[];qrs={}
        for i,(e,status) in enumerate(specs):
            rs=source(f'edge-{i}',e)
            for x in rs:
                reg.add(x);full=tok.ids(x.raw);tok.prove(x,full)
            graph.append((e,status,rs))
        for tag,q in queries:
            rs=query_receipts('query-'+tag,q);qrs[tag]=rs
            if tag!='no_source':
                for r in rs:reg.add(r);tok.prove(r,tok.ids(r.raw))
        edge_index=EdgeIndex(owner,scope,tuple(schemas.values()),cap=128);rows=();anchors={}
        def q_for(r):
            _,ids=tok.prove(r,tok.ids(r.raw));sdr=torch.stack([enc.encode_token_id(t) for t in ids]).amax(0)
            q=torch.nn.functional.normalize(enc.w_proj@sdr,dim=0)
            return q,ids
        # Real source-only native anchor row once per exact actual scoped identity.
        for e,status,rs in graph:
            r=rs[0];q,ids=q_for(r)
            if r.key in anchors:
                req(torch.equal(anchors[r.key][1],q),'same exact identity anchor differs');continue
            bank=capture_bank(owner);stage=scope.stage(owner,bank,rows,r,q.numpy(),ids,[],1.)
            req(stage is not None and stage.status=='APPEND' and not stage.execution_permitted,'actual source-only anchor append')
            scope.validate_stage(owner,bank,rows,stage)
            for k in FIELDS:setattr(owner,k,getattr(stage.bank,k).detach().clone())
            rows=stage.rows;anchors[r.key]=(stage.row,q);c['native_anchor_appends']+=1
        snapshot=owner.digest()
        cues=[]
        # Observe independent source testimony through actual native scoped read
        # and issued same-lease current row receipt, not fabricated FactView.
        for i,(e,status,rs) in enumerate(graph):
            cue=edge_index.declare(owner,Cue(schemas[e.relation],rs,(e.context,),()))
            req(cue is not None,'declared observed cue')
            q,ids=q_for(cue.anchor);sdr=ReadoutMath.compute_cortical_sdr2048(list(ids))
            with ReadLease(owner,scope,rows) as lease:
                decision=lease.cleanup(owner,cue.anchor.raw.decode(),cue.anchor,q,sdr)
                req(decision.authority and not decision.execution_permitted and decision.receipt.row==anchors[cue.anchor.key][0],'actual edge source row')
                req(edge_index.observe(owner,cue,lease,decision,f'obs-{i}',status),'actual native observed edge')
                c['native_observation_receipts']+=1
            cues.append((e,cue))
        assert owner.digest()==snapshot
        edges=sorted({e for e,_ in cues})
        candidates=list(itertools.product(edges,edges))
        def actual_statuses():
            statuses=collections.defaultdict(list)
            for e,cue in cues:
                q,ids=q_for(cue.anchor);sdr=ReadoutMath.compute_cortical_sdr2048(list(ids))
                with ReadLease(owner,scope,rows) as lease:
                    decision=lease.cleanup(owner,cue.anchor.raw.decode(),cue.anchor,q,sdr)
                    v=edge_index.read(owner,cue,lease,decision)
                    req(not v.execution_permitted and v.native_trace_status=='UNBOUND_FACT_TRACE','no learned trace or execution authority')
                    statuses[e].append(v.status)
            return statuses
        idx_counts=edge_index.counts()
        for phase in ('before','after_revoke'):
            if phase=='after_revoke':reg.revoke(graph[3][2][1].occurrence_id) # D->C positive evidence partner revoked
            statuses=actual_statuses()
            observed={e for e,ss in statuses.items() if 'OBSERVED' in ss}
            req(observed==clean_oracle(graph,reg),'actual current observed edge set differs from exact source scan')
            c['current_edge_set_exact']+=1
            for ss in statuses.values():
                for st in ss:c['fact_view_'+st]+=1
            if phase=='before':
                amb=next(q for tag,q in queries if tag=='ambiguous')
                pathset=sorted(graph_oracle(graph,reg,amb));req(len(pathset)==2,'two independent middle paths')
                for d in (64,256):
                    for mode in ('directed','bag'):
                        code=Signatures(seed,d,mode)
                        first,second=pathset
                        c[f'{mode}{d}_same_endpoint_middle_distinct']+=int(not __import__('numpy').array_equal(code.pair(first),code.pair(second)))
                        c[f'{mode}{d}_reverse_step_order_distinct']+=int(not __import__('numpy').array_equal(code.pair(first),code.pair(first[::-1])))
            for tag,q in queries:
                rs=qrs[tag]
                ready=all(reg.current(r) for r in rs)
                if not ready:
                    req(tag=='no_source','unexpected stale query')
                    c['no_source_refused']+=1
                    continue
                # Independently enrolled query exact source literal bytes and path terms.
                expected=query_receipts('query-'+tag,q)
                req(rs==expected and all(r.scope==q.world for r in rs),'exact current declared query source/context/role')
                for r in rs:tok.prove(r,tok.ids(r.raw))
                exact={(a,b) for a in observed for b in observed if matches((a,b),q)}
                oracle=graph_oracle(graph,reg,q)
                req(exact==oracle,'native current edge index vs direct source oracle mismatch')
                c['exact_path_oracle_agrees']+=1;c['exact_paths']+=len(exact)
                c['exact_ambiguous']+=int(len(exact)>1);c['exact_none']+=int(not exact)
                rr=dict(seed=seed,phase=phase,tag=tag,query=dataclasses.asdict(q),exact=[tuple(dataclasses.asdict(e) for e in pair) for pair in sorted(exact)],vsa={})
                for d in (64,256):
                    for mode in ('directed','bag'):
                        code=Signatures(seed,d,mode);order,scores=code.rank(candidates,q)
                        # Same all-pair candidate set and byte budget; no actual authority from rank.
                        for k in (4,16):
                            cap=f'{mode}{d}_top{k}';selected=[candidates[int(i)] for i in order[:k]]
                            valid={p for p in selected if p[0] in observed and p[1] in observed and matches(p,q)}
                            req(valid==set(selected)&exact,'candidate-specific current view validation differs from exact path oracle')
                            prefix=f'{cap}'
                            c[prefix+'_queries']+=1;c[prefix+'_target_paths']+=len(exact);c[prefix+'_retrieved_current_paths']+=len(valid)
                            c[prefix+'_complete_path_sets']+=int(valid==exact)
                            c[prefix+'_positive_complete_sets']+=int(bool(exact) and valid==exact)
                            c[prefix+'_invalid_raw_candidates']+=len(selected)-len(valid)
                            c[prefix+'_false_unique_if_incomplete']+=int(len(exact)>1 and len(valid)==1)
                            rr['vsa'][cap]=dict(retrieved=len(valid),complete=valid==exact,raw_invalid=len(selected)-len(valid))
                records.append(rr)
            req(edge_index.counts()==idx_counts and owner.digest()==snapshot,'path proposal modified observed edge/native bank')
        # Native current source row cannot be resolved from forged/foreign lease.
        e,cue=cues[0];q,ids=q_for(cue.anchor)
        with ReadLease(owner,scope,rows) as l:
            d=l.cleanup(owner,cue.anchor.raw.decode(),cue.anchor,q,ReadoutMath.compute_cortical_sdr2048(list(ids)))
            fake=dataclasses.replace(d,receipt=dataclasses.replace(d.receipt))
            req(edge_index.read(owner,cue,l,fake).status=='NO_AUTHORITY','forged row receipt accepted');c['forged_receipt_refused']+=1
        req(owner.digest()==snapshot,'final owner mutation')
    for k,v in {'exact_path_oracle_agrees':52,'exact_paths':16,'exact_ambiguous':2,'exact_none':38,'current_edge_set_exact':4,
                'native_anchor_appends':24,'native_observation_receipts':36,'no_source_refused':4,'forged_receipt_refused':2,
                'directed256_top16_retrieved_current_paths':16,'directed64_top16_retrieved_current_paths':16,
                'directed64_top4_false_unique_if_incomplete':2,'bag256_top16_retrieved_current_paths':10}.items():
        req(c[k]==v,'changed qualification '+k)
    return dict(scope='actual native scoped CA3 source-only EdgeIndex observations with detached VSA candidate proposal; no fact trace, execution, or new fact',torch=torch.__version__,counts=dict(c),records=records,signature_budget_bytes=[64,256])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('p58',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.p58,a.assets),indent=2,sort_keys=True)+'\n')
