"""Locked actual U16 author scope transfer for explicit graph objectives."""
import argparse
import json
from itertools import combinations
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.goa_yellow.benchmark_u16_context_transfer import load_reference, collect_reference
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
from experiments.knowledge_core_unification.goa_yellow.extraction import GraphRequest, ExtractionBudget, extract_view
from experiments.knowledge_core_unification.goa_yellow.fact_compatibility import classify_fact_pairs
from experiments.knowledge_core_unification.goa_yellow.operators import CompatibilityGraph
from experiments.knowledge_core_unification.goa_yellow.cardinality_topology import cardinality_compatibility_witness
from experiments.knowledge_core_unification.goa_yellow.benchmark_adaptive_graph_batch import pack, exact_k3
from experiments.knowledge_core_unification.goa_yellow.qualified_graph_batch import GraphBatchTask, OBJECTIVES, read_graph_batch
from experiments.knowledge_core_unification.goa_yellow.seeded_graph_batch import read_seeded_graph_batch, M
from experiments.knowledge_core_unification.goa_yellow.full_vertex_graph_batch import read_full_vertex_graph_batch
from experiments.knowledge_core_unification.goa_yellow.post_clique_k3_bound_batch import read_post_clique_bound_batch
from experiments.knowledge_core_unification.goa_yellow.component_k3_bound_batch import read_component_k3_batch

CAP=100_000_000
OWNER='u16-authored-observed-scope-transfer'

def oracle_graph(world,view):
    actual=tuple(world.records[e.id] for e in view.edges)
    ids=tuple(sorted(f.key for f in actual)); pos=[]; hard=[]
    for a,b in combinations(actual,2):
        same=(a.scope,a.subject,a.role)==(b.scope,b.subject,b.role)
        if same and a.obj!=b.obj and world.schema[a.role].functional:
            hard.append(tuple(sorted((a.key,b.key))))
        elif (same and a.obj==b.obj) or (a.source==b.source and (a.subject==b.subject or
             (a.obj==b.subject and world.schema[a.role].target==world.schema[b.role].domain) or
             (b.obj==a.subject and world.schema[b.role].target==world.schema[a.role].domain))):
            pos.append(tuple(sorted((a.key,b.key))))
    g=CompatibilityGraph.from_edges(ids,pos,hard)
    q=classify_fact_pairs(world,scope=view.context,version=world.version,scope_version=view.scope_version,keys=ids,budget=len(ids)+len(ids)*(len(ids)-1)//2)
    assert q.complete and CompatibilityGraph.from_edges(q.ids,q.compatible,q.forbidden)==g
    return g

def run(root,manifest):
    c,t,bench,w,pins=load_reference(root,manifest);b=bind_hkb_read(c.read);maps,_,_,_,vocab=collect_reference(c,t,bench); panels=[]
    for entry in maps.values():
        world=entry['world'];family=entry['family'];roles=tuple(sorted(world.schema))
        for scope in sorted(world.scope_versions):
            subjects=tuple(sorted(world.entities if family=='chess' else vocab[scope]))
            for k in sorted({1,min(8,len(subjects)),len(subjects)}):
                ss=subjects[:k];q=GraphRequest(OWNER,world.version,scope,roles,1,subjects=ss,expected_scope_version=world.scope_versions[scope]);eb=ExtractionBudget(max_seeds=k,max_roles=len(roles),max_role_checks=k*len(roles),max_lookups=k*len(roles),max_rows=512,max_edges=512,max_nodes=512,max_work_units=CAP)
                panel=dict(family=family,labels=entry['labels'],generation=world.version,scope=scope,scope_version=world.scope_versions[scope],seeds=k,roles=roles,rows=[]);panels.append(panel)
                v=extract_view(world,q,eb,owner=OWNER);panel['extract_status']=v.status if hasattr(v,'status') else ('complete' if v.complete else 'refused')
                if not v.complete:continue
                g=oracle_graph(world,v);n=g.size;panel['vertices']=n;panel['positive_pairs']=sum(x.bit_count() for x in g.rows)//2;panel['hard_pairs']=sum(x.bit_count() for x in g.forbidden)//2
                truth=cardinality_compatibility_witness(world,v,eb,owner=OWNER,total_budget=CAP,mode='cardinality_direct');panel['oracle_status']=truth.status if hasattr(truth,'status') else ('qualified' if truth.ok else 'refused')
                if not truth.ok or not truth.independently_optimal:continue
                omega=truth.cardinality;kp=exact_k3(g) if n<=12 else None;panel.update(maximum=omega,exact_k3=kp)
                if n<=12:assert omega==max(m.bit_count() for m in range(1<<n) if all((g.rows[i]&m).bit_count()>=m.bit_count()-1 for i in range(n) if m>>i&1))
                for cap in (150*max(n,1),600*max(n,1),900*max(n,1),CAP):
                    for im in ('direct_cover','disjoint_cover'):
                        task=GraphBatchTask(q,OBJECTIVES,50,M,im)
                        fixed=read_graph_batch(b,world,task,extraction_budget=eb,total_budget=cap)
                        seeded=read_seeded_graph_batch(b,world,task,extraction_budget=eb,total_budget=cap,mode='upper_first').batch
                        full=read_full_vertex_graph_batch(b,world,task,extraction_budget=eb,total_budget=cap,mode='full_exact').batch
                        post=read_post_clique_bound_batch(b,world,task,extraction_budget=eb,total_budget=cap)
                        comp=read_component_k3_batch(b,world,task,extraction_budget=eb,total_budget=cap)
                        fixed_post=read_post_clique_bound_batch(b,world,task,extraction_budget=eb,total_budget=cap,baseline='fixed')
                        fixed_comp=read_component_k3_batch(b,world,task,extraction_budget=eb,total_budget=cap,baseline='fixed')
                        arms={name:pack(r,g,omega,kp) for name,r in (('fixed',fixed),('seeded',seeded),('all_vertex',full),('post',post.batch),('component',comp.batch),('fixed_post',fixed_post.batch),('fixed_component',fixed_comp.batch))}
                        assert seeded.maximum==fixed.maximum==post.batch.maximum==comp.batch.maximum==fixed_post.batch.maximum==fixed_comp.batch.maximum
                        for old,new in ((seeded,post.batch),(post.batch,comp.batch),(fixed,fixed_post.batch),(fixed_post.batch,fixed_comp.batch)):
                            if old.interval:assert new.interval and new.interval.lower==old.interval.lower and new.interval.U<=old.interval.U
                            if old.complete:assert new.complete
                        panel['rows'].append(dict(cap=cap,interval_method=im,arms=arms,post=post.used_bound,component=comp.used_component,post_reason=post.reason,component_reason=comp.reason,fixed_post=fixed_post.used_bound,fixed_component=fixed_comp.used_component,fixed_post_reason=fixed_post.reason,fixed_component_reason=fixed_comp.reason))
        print('map',len({x['generation'] for x in panels}), 'panels',len(panels),flush=True)
    return dict(reference_pins=pins,authored_maps=len(maps),panels=panels,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('FIXED_BASELINE_GRAPH_PROTOCOL.md').read_bytes()).hexdigest(),production_admitted=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',required=True);a.add_argument('--manifest',required=True);a.add_argument('--out',required=True);z=a.parse_args();d=run(z.root,z.manifest);Path(z.out).write_text(json.dumps(d,sort_keys=True,ensure_ascii=False)+'\n')
