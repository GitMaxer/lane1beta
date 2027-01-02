"""Fresh high-scope exact compact relations, explicit pair expansion controls."""
import argparse,json,zlib
from dataclasses import asdict,replace
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .context_comparison import read_context_comparison,ContextComparisonBudget
from .context_comparison_groups import ContextPairRequest,read_context_comparison_groups,read_context_requested_pairs
from .test_context_comparison import fixture,oracle_slot,oracle_pair

def actual_inventory(w,i):
    slots=tuple(oracle_slot(w,spec,s,c) for spec in i.scopes for c in spec.constraints for s in i.subjects)
    keys=[];menus={spec.context:set(spec.constraints) for spec in i.scopes};seen=set()
    for x in slots:
        key=(x.subject,x.constraint)
        if key not in seen:seen.add(key);keys.append(key)
    by={(x.context,x.subject,x.constraint):x for x in slots}
    contexts={k:tuple(spec.context for spec in i.scopes if k[1] in menus[spec.context]) for k in keys}
    return slots,tuple(keys),contexts,by

def strong_bytes(r,method):
    # Strong nonredundant serialization: original full comparisons entries
    # already contain every requested raw receipt, so omit duplicate .slots.
    if method.startswith('full_'):
        payload=dict(scope_statuses=[asdict(x) for x in r.scope_statuses],comparisons=[asdict(x) for x in r.comparisons])
    else:
        payload=dict(scope_statuses=[asdict(x) for x in r.scope_statuses],slots=[asdict(x) for x in r.slots],
                     groups=[asdict(x) for x in r.groups],expanded_blocks=[asdict(x) for x in r.expanded_blocks])
    raw=json.dumps(payload,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
    return len(raw),len(zlib.compress(raw,9))

def validate_groups(r,keys,contexts,by,i):
    assert tuple((g.subject,g.constraint) for g in r.groups)==keys
    for g in r.groups:
        key=g.subject,g.constraint;actual={}
        for cls in g.classes:
            signature=(cls.status,cls.qualified,cls.scope_current,cls.values,cls.selected_source_groups,cls.current_source_groups)
            for ctx in cls.contexts:
                assert ctx not in actual;actual[ctx]=signature
        assert set(actual)==set(contexts[key])
        assert g.requested_contexts==contexts[key]
        assert g.not_requested_contexts==tuple(s.context for s in i.scopes if s.context not in contexts[key])
        for ctx,sig in actual.items():
            x=by[ctx,key[0],key[1]]
            assert sig==(x.status,x.qualified,x.scope_current,x.values,x.selected_source_groups,x.current_source_groups)

def validate_pairs(blocks,requests,by):
    got={}
    for block in blocks:
        for p in block.pairs:
            k=(block.subject,block.constraint,p.left_context,p.right_context);assert k not in got
            got[k]=p
    assert set(got)==set(requests)
    for key,pair in got.items():
        s,c,left,right=key
        assert pair==oracle_pair(by[left,s,c],by[right,s,c])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--hkb-core',required=True);parser.add_argument('--json',required=True);parser.add_argument('--seeds',type=int,default=4);a=parser.parse_args()
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('agreement','source_only','different','missing_conflict','unequal','heterogeneous','stale_scope')
    methods=('full_union','full_role','groups','groups_all','direct_all','groups_subset','direct_subset')
    caps=(32768,65536,131072,262144,524288,1000000,5000000)
    limits=ContextComparisonBudget(max_scopes=32,max_subjects=32,max_roles_per_scope=32,max_requested_slots=8192,
        max_rows_per_scope=4096,max_total_rows=32768,max_nodes_per_scope=4096,max_comparison_entries=16384,max_pairs=16384)
    rows=[];slot_oracles=potential_pairs=verified_members=pair_checks=full_checks=0;maps=0
    for family,kind in enumerate(kinds):
        for j in range(a.seeds):
            seed=968000+family*100+j;scopes=(12,24,32,32)[j%4];subjects=(4,4,4,8)[j%4];roles=(4,6,6,8)[j%4]
            base='agreement' if kind=='stale_scope' else kind
            w,i=fixture(c,seed,subjects,roles,scopes,base)
            if kind=='stale_scope':
                ctx=i.scopes[-1].context;row=w.lookup(ctx,'s0','r0')[0]
                w=w.revise(retract=(row.key,),add=(replace(row,source='new-group'),));i=replace(i,generation=w.version)
            truth,keys,members,by=actual_inventory(w,i);slot_oracles+=len(truth);maps+=1
            count=sum(len(v)*(len(v)-1)//2 for v in members.values());potential_pairs+=count
            all_requests=tuple((key[0],key[1],a,b) for key in keys for j,a in enumerate(members[key]) for b in members[key][j+1:]) if count<=limits.max_pairs else ()
            requested=tuple(ContextPairRequest(k[0],k[1],members[k][-1],members[k][0]) for k in keys if len(members[k])>1)[:8]
            subset=tuple((r.subject,r.constraint,r.left_context,r.right_context) for r in requested)
            for cap in caps:
                for method in methods:
                    if method.startswith('full_'):
                        r=read_context_comparison(binding,w,i,budget=cap,method='scope_union' if method=='full_union' else 'role_batch',limits=limits)
                        good=r.comparison_complete
                        groups_ok=False;expanded=sum(len(x.pairs) for x in r.comparisons)
                        if good:
                            assert r.slots==truth and count<=limits.max_pairs and expanded==count
                            pairs={(x.subject,x.constraint):x.pairs for x in r.comparisons}
                            assert set(pairs)==set(keys)
                            for key,ps in pairs.items():
                                expected=tuple(oracle_pair(by[a,key[0],key[1]],by[b,key[0],key[1]]) for j,a in enumerate(members[key]) for b in members[key][j+1:])
                                assert ps==expected;pair_checks+=len(ps)
                            full_checks+=1
                        work=r.work_units;slot_work=r.cost.extraction+r.cost.verification+r.cost.projection;gwork=0;vwork=0;ework=r.cost.comparison
                    else:
                        fn=read_context_requested_pairs if method.startswith('direct_') else read_context_comparison_groups
                        r=fn(binding,w,i,budget=cap,limits=limits,
                             expand_all=method.endswith('_all'),pair_requests=requested if method.endswith('_subset') else None)
                        groups_ok=r.groups_independently_verified;expanded=r.expanded_pair_count
                        good=groups_ok if method=='groups' else r.expansion_complete
                        if groups_ok:
                            assert r.slots==truth and r.potential_pair_count==count
                            validate_groups(r,keys,members,by,i);verified_members+=sum(len(c.contexts) for g in r.groups for c in g.classes)
                        if r.expansion_complete:
                            assert r.slots==truth
                            expected=all_requests if method.endswith('_all') else subset
                            assert expanded==len(expected)
                            validate_pairs(r.expanded_blocks,expected,by);pair_checks+=expanded
                        work=r.work_units;slot_work=r.slot_work;gwork=r.group_work;vwork=r.partition_verification_work;ework=r.expansion_work
                    assert work<=cap and not r.identity_inferred and not r.cross_scope_truth and not r.temporal_order_inferred and not r.execution_permitted and not r.write_permitted
                    if cap==5000000:
                        if method in ('groups','groups_subset','direct_subset') or count<=limits.max_pairs:assert good,(kind,scopes,method,r.reason,count)
                        else:assert not good,(kind,scopes,method,r.reason,count)
                    raw=packed=0
                    if good and cap==5000000:raw,packed=strong_bytes(r,method)
                    rows.append(dict(kind=kind,scopes=scopes,seed=seed,cap=cap,method=method,complete=int(good),groups=int(groups_ok),potential=count,
                        expanded=expanded,work=work,slot_work=slot_work,group_work=gwork,verify_work=vwork,expand_work=ework,raw_bytes=raw,zlib9_bytes=packed))
    summary=[]
    for group in (*kinds,12,24,32,'ALL','COMPARABLE_FULL','OVERFLOW'):
        for cap in caps:
            for m in methods:
                sub=[r for r in rows if r['cap']==cap and r['method']==m and (group=='ALL' or group==r['kind'] or group==r['scopes']
                    or group=='COMPARABLE_FULL' and r['potential']<=limits.max_pairs or group=='OVERFLOW' and r['potential']>limits.max_pairs)]
                if not sub:continue
                good=[r for r in sub if r['complete']]
                summary.append(dict(group=group,cap=cap,method=m,attempts=len(sub),complete=len(good),groups_complete=sum(r['groups'] for r in sub),
                    expanded=sum(r['expanded'] for r in sub),median_work=median(r['work'] for r in sub),median_qualified_work=median(r['work'] for r in good) if good else None,
                    median_group_work=median(r['group_work'] for r in good) if good else None,median_verify_work=median(r['verify_work'] for r in good) if good else None,
                    median_expansion_work=median(r['expand_work'] for r in good) if good else None,raw_bytes=sum(r['raw_bytes'] for r in good),zlib9_bytes=sum(r['zlib9_bytes'] for r in good)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,actual_maps=maps,independent_actual_slot_oracles=slot_oracles,potential_pairs_in_all_fixtures=potential_pairs,
                same_total_trials=len(rows),actual_verified_group_members=verified_members,exact_materialized_pair_checks=pair_checks,
                full_pair_program_checks=full_checks,wrong_definitive=0,summary=summary)
    Path(a.json).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items()if k!='summary'},indent=2))
    print(json.dumps([r for r in summary if r['group'] in ('ALL','COMPARABLE_FULL','OVERFLOW') and r['cap']==5000000],indent=2))
if __name__=='__main__':main()
