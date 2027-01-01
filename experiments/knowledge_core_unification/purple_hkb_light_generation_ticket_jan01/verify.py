"""Independent exact record SHA and bounded ticket proof result checks."""
from pathlib import Path
from ..purple_hkb_continuous_interaction_jan01.records import load
def require(c,m):
    if not c:raise ValueError(m)
def main():
    records=list(load(Path(__file__).parent));qualified=0;hardened=0;collected=0;pending=0
    for d in records:
        if 'external_reseal_blocked'not in d:
            require(not d['complete_initial']['admitted']['accepted']or not d['reuse_initial']['admitted']['accepted'],'incomplete qualified record');continue
        qualified+=1;require(d['complete_heap']==d['reuse_heap']<=4096 and d['seal_heap']==104,'bounded shared model mismatch')
        require(d['external_reseal_blocked'] and all(v for k,v in d['ticket_negative'].items()if k!='bytes')and d['ticket_negative']['bytes']==16,'ticket negative failure')
        require(d['reuse_initial']['bootstrap']['reconstructed']==list(range(8)) and d['final_audit']['inventory']['reconstructed']==list(range(8)),'full independent audit missing')
        for k,index,dependent in (('dependent_prior',2,True),('unrelated_prior',5,False)):
            v=d[k];require(v['exact_all'] and v['old_category_current']==(not dependent),'prior identity lifecycle failure')
            for field in ('reuse_invalidate_audits','reuse_replace_audits'):
                m=v[field][0]['inventory'];require(m['reconstructed']==[index] and m['old_stamp_graph_extra']==0 and m['old_ticket_extra']==16,'changed prior source proof mismatch')
            require(not v['reuse_outside_audits'][0]['inventory']['reconstructed'],'unchanged rebind reconstructed source')
        require(len(d['stages'])==2 and d['initial_perf']['scope_counts']==dict(near_exact=32,refused=0,wrong=0),'initial actual held mismatch')
        if d['ticket_negative'].get('paired_model_reseal'):
            hardened+=1;require(d['ticket_negative']['private_audit_issuance'],'private issuance guard missing')
        for s in d['stages']:
            require(s['exact_all'] and s['performance']['scope_counts']==dict(near_exact=32,refused=0,wrong=0),'actual held mismatch')
            require(not s['lag_complete']['accepted']and not s['lag_reuse']['accepted'],'stale independent guard admitted')
            for k,i in (('target',0),('guard',1)):
                v=s[k+'_reuse']['audits'][0]['inventory'];o=s[k+'_complete']['audits'][0]['inventory'];require(v['reconstructed']==[i] and v['reused']==[j for j in range(8)if i!=j] and v['old_stamp_graph_extra']==0 and v['old_ticket_extra']==16 and v['current_ticket_bytes']==128 and o['old_stamp_graph_extra']>16,'source reconstruction/old graph proof mismatch')
            a=s['admit_reuse']['independent_audits'][0];require(not a['inventory']['reconstructed']and a['inventory']['reused']==list(range(8))and a['model']['active']==16,'publication model proof missing')
            if s.get('old_target_and_guard_stamp_collected'):collected+=1
            if s['target_reuse'].get('pending_not_readable') and s['guard_reuse'].get('pending_not_readable'):pending+=1
    require(qualified>=5 and hardened>=3 and collected>=4 and pending>=2,'missing complete hardened actual weakref/pending publication replay')
    print(f'{len(records)} exact records; {qualified} qualified matched, {hardened} private-hardened, {collected} weakref-verified stages, {pending} fail-closed pending stages')
if __name__=='__main__':main()
