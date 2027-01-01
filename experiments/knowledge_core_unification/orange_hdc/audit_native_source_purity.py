"""Detached audit of witnessed source rank -> native memory vote -> Mesh provenance."""
import hashlib,json,sys
from pathlib import Path
import panel as rp
from native_flat_scope import require
from verify_native_source_history import expected_fact
from bpe_input import BPECodec
from source_bound_sbc import rank

def join_trace(a,slot_by_source):
    output=[]
    recalls={}
    for r in a['actual_retrieval']:
        recalls.setdefault((r['source'],r['hippo_tick'],tuple(r['returned'])),[]).append(r)
    meshes={}
    for r in a['actual_mesh_recall_trace']:
        meshes.setdefault((r['source'],r['physical_tick']),[]).append(r)
    for v in a['actual_vote_trace']:
        sid=v['source'];slot=slot_by_source[sid];ret=v['retained_observed']
        rs=recalls.get((sid,v['retained_tick'],tuple(ret['returned'])),[]) if ret is not None and ret['source']==sid else []
        r=rs[0] if len(rs)==1 else None
        if r is not None:
            require(v['token_age']==v['token_index']-r['theta_token_index'] and v['physical_age']==v['hippo_tick']-r['hippo_tick'],'retained recall clock lineage')
        comps=v['vote_meta'].get('retrieval_diagnostics',{}).get('episode_comparisons',[])
        positive={c['dht_episode_id'] for c in comps if c['status']=='positive' and c['strength']>0}
        zero={c['dht_episode_id'] for c in comps if c['strength']==0}
        ms=meshes.get((sid,v['physical_tick']),[])
        require(len(ms)<=1,'unique observed physical Mesh receipt')
        mesh=ms[0] if ms else None
        meshids=set(mesh['provenance'].get('mesh_source_episode_ids',[])) if mesh else set()
        if r is not None:
            require(positive|zero<=set(r['returned']) and meshids<=set(r['returned']),'native retained source lineage subset')
        output.append(dict(source=sid,first=not v['prefix'],joined=r is not None,vote_count=v['vote_count'],positive_inside=sorted(positive&slot),positive_outside=sorted(positive-slot),zero_outside=sorted(zero-slot),mesh_inside=sorted(meshids&slot),mesh_outside=sorted(meshids-slot),mesh_nonzero=bool(mesh and mesh['cue_norm']>0),physical_age=v['physical_age'],token_age=v['token_age']))
    return output

def run(path,assets):
    raw=path.read_bytes();x=json.loads(raw)
    require(x['status']=='complete' and x['root_restored'],'terminal actual fork')
    p={q.source_id:q for q in rp.source_panel()};facts=rp.observed_facts();codec=BPECodec(assets);keys={};exact={}
    for l in x['lessons']:
        q=p[l['sid']];w=l['actual_source_write_witnesses'][0];s=w['source']
        require(w['status']=='witnessed_historical_write' and s['raw_sha']==hashlib.sha256(q.raw).hexdigest() and s['source_bpe']==list(codec.tokens(q.raw)[0]) and s['fact_evidence']==expected_fact(q,facts),'independent historical source witness')
        eid=w['episode_id'];require(eid not in keys,'unique historical ID');keys[eid]=q.key+(q.context.literal,q.operation);exact[eid]=q.source_id
    rows=[{**r,'codes':tuple(tuple(c)for c in r['codes']),'key':tuple(r['key'])}for r in x['historical_address_roster']]
    require(set(keys)=={r['episode_id']for r in rows} and all(keys[r['episode_id']]==r['key'] and exact[r['episode_id']]==r['source'] for r in rows),'historical exact source roster')
    slots={sid:{i for i,k in keys.items()if k==p[sid].key+(p[sid].context.literal,p[sid].operation)}for sid in x['panel']}
    output={}
    for name,a in x['arms'].items():
        require(a['root_restored'],'native read restored')
        rrows=[]
        for r in a['actual_retrieval']:
            sid=r['source'];slot=slots[sid];ids=r['returned'];require(set(r['slot_ids'])==slot and set(r['exact_source_ids'])=={i for i,s in exact.items()if s==sid},'independent semantic slot and source')
            val=dict(source=sid,inside=[i for i in ids if i in slot],outside=[i for i in ids if i not in slot],missing=sorted(slot-set(ids)),top_inside=bool(ids and ids[0] in slot),top_exact=bool(ids and exact[ids[0]]==sid))
            if name=='cue_token_bound' and r['research_override']:
                raw_query=tuple(tuple(c)for c in r['raw_query'])
                within=rank(raw_query,[v for v in rows if v['episode_id'] in slot],x['geometry'][1],x['geometry'][2])
                want=[(i,round(v/x['geometry'][0],4))for i,v in within]
                got=[(i,v)for i,v in zip(ids,r['returned_scores'])if i in slot]
                val.update(direct_raw=want,bound_within=got,within_score_exact=want==got)
            rrows.append(val)
        output[name]=dict(correct=a['correct'],rank=rrows,votes=join_trace(a,slots))
    return dict(status='complete',seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),arms=output,no_native_return=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2)+'\n')
