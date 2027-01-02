"""N19 actual current HKB geometry and actual archived native witnesses.

No new native owner, training, restored Page construction, or native ticks.
Archives are explicitly frozen diagnostics; no checkpoint/issuer was supplied.
"""
from dataclasses import asdict,replace
import gzip,json
from hashlib import sha256
from pathlib import Path
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.witness import setup_external,refused
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.hkb.superposition import _probe,Memory
from experiments.knowledge_core_unification.hkb.bound_world import record,ROLES as EXTERNAL_ROLES
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec
from .diagnostic import GeometryObservationSession,compare_archived_policy,compare_archived_events,compare_live_input

ROOT=Path(__file__).resolve().parents[1]
ARCHIVES={n:ROOT/d/'RESULTS.json'for n,d in ((12,'goa_orange_native_transport_receipt'),(13,'goa_orange_native_transport_selection'),(14,'goa_orange_native_physical_provenance'),(15,'goa_orange_native_event_policy'))}
POSITIVE=ROOT/'goa_orange_native_conjunction'/'TWIN_RESULTS.json.gz'


def sha(path):return sha256(path.read_bytes()).hexdigest()


def spec_for(q,labels,key='source-local'):
    scope,context,time,*_=q.address
    return RegionSpec(key,scope,context,time,labels,(_probe(q.address).wire(),))


def archive_collisions(archives):
    groups={}
    for n,r in archives.items():
        for row in r['rows']:
            if n==12:event=row['receipt']['event_key']
            elif n==13:event=row['source_read']['acquired_event']
            elif n==14:event=row['empty']['actual_chosen']['event_key']
            else:event=row['empty']['actual_stock_page_event']
            groups.setdefault(event,[]).append((n,row['native_seed'],event))
    result=[]
    for event,rows in groups.items():
        for i,a in enumerate(rows):
            for b in rows[i+1:]:
                verdict=compare_archived_events(a,b)
                if verdict=='event_key_collision_distinct_owner_refused':result.append(dict(event=event,a=a,b=b,status=verdict))
    return result


def positive_archive(path):
    raw=path.read_bytes();doc=json.loads(gzip.decompress(raw));row=next(r for r in doc['rows']if r['seed']==13007)
    panel=next(p for p in row['panels']if p['prompt']=='ace');pins=panel['g16']['selected_pins'];role_names=tuple(p['role']for p in pins);assert role_names==('object','relation','context')
    assert len({(p['key'],p['page_revision'],p['page_sha'],p['event'],p['zone'])for p in pins})==1
    assert panel['g16']['status']=='candidate_only'and panel['same_literal_source']
    source=pins[0]['event'].split(':')[-1];joins={}
    for name in ('observe','goa'):
        a=panel['arms'][name];receipt=a['receipt'];assert receipt['role_pins']==pins and receipt['native_source']==source and not receipt['execution_permitted']
        rows=[];doses={tuple(x['key']):x for x in a['doses']};frames={(f['position'],f['tick']):f for f in a['frames']}
        for w in receipt['windows']:
            for e in w['exposures']:
                role=pins[e['role_index']];key=(w['position'],e['tick'],role['zone'],role['role']);d=doses[key];f=frames[(w['position'],e['tick'])]
                assert d['record']==role['key']and d['geometry']==role['lane_sha']and e['base_sha']==d['base']and e['afferent_sha']==d['afferent']and e['dose']==d['applied'] and role['zone']in f['active']
                # Archived frame hashes are present but raw arrays not stored;
                # cannot recompute raw N14 independent physical event counts.
                assert all(isinstance(e[k],str)and len(e[k])==64 for k in ('spikes_sha','mesh_sha','final_source_sha'))
                rows.append(dict(role=role['role'],tick=e['tick'],zone=role['zone'],dose=e['dose'],status=e['status'],archived_frame_hashes_present=True))
        assert len(rows)==len(doses)and a['tokens']==[7]and a['finish']=='learned_eos'and a['qualification']['qualified']
        joins[name]=rows
    old=panel['old_after_matched_wrong'];assert [(v['prompt'],v['tokens'],v['finish'],v['same_prior'])for v in old]==[('ace',[7],'learned_eos',True),('ade',[7],'learned_eos',True)]
    return dict(archive_sha=sha256(raw).hexdigest(),native_owner_seed=13007,known_seen_positive='ace',held_positive='ade',tokens=[7],natural_eos=True,discriminative_skill_qualified=False,old_retention_archived=True,source_carrier=source,page_event=pins[0]['event'],role_refs=pins,archived_role_frame_joins=joins,raw_frame_tensors_available=False,current_live_owner_available=False,source_packet_association_available=False,status='archived_positive_anchor_not_requalified',native_ticks_added=0,execution_permitted=False)


def run_pair(source_seed,policy_row,positive):
    body,m,states,a,b,qa,qb=setup_external(source_seed);labels=tuple(LABELS[k]for k in sorted(states[a]));sa=spec_for(qa,labels);sb=spec_for(qb,labels)
    g=GeometryObservationSession(m,qa,sa);o=g.observation;alt_g=GeometryObservationSession(m,qb,sb);alt=alt_g.observation
    # Same actual HKB target anchor does not identify a directed source input.
    assert o.anchor==alt.anchor and o.identity==alt.identity and o.address!=alt.address and o.pins!=alt.pins and o.carrier_sha!=alt.carrier_sha
    args=dict(memory=m,qualified=qa,spec=sa,archive_row=policy_row,phase='empty',experiment_owner=policy_row['native_seed'])
    result=compare_archived_policy(g,o,**args);assert result.status=='historical_input_match_only'and not result.joined_authority
    second=compare_archived_policy(alt_g,alt,memory=m,qualified=qb,spec=sb,archive_row=policy_row,phase='new_distinct_overlap',experiment_owner=policy_row['native_seed'])
    assert second.stock_lane_record=='input-0'and second.prospective_lane_record=='source'and second.native_event!=second.prospective_event and not second.actual_admission_performed
    assert positive['source_carrier'] not in (o.carrier_sha,alt.carrier_sha)
    fail={}
    fail['same_anchor_different_directed_source']=refused(lambda:g.validate(o,m,qb,sb))
    fail['archived_policy_against_alternate_source']=refused(lambda:compare_archived_policy(alt_g,alt,**(args|dict(memory=m,qualified=qb,spec=sb))))
    # Alter the packet independently of spec metadata, check both exact.
    for name,i,new in (('scope',0,'other-scope'),('context',1,'other-context'),('time',2,qa.address[2]+1),('predicate',3,'other-predicate'),('from_role',4,'other-from-role'),('to_role',6,'other-to-role')):
        wrong=list(qa.address);wrong[i]=new
        wrong_spec=replace(sa,packets=(_probe(tuple(wrong)).wire(),))
        fail['query_'+name]=refused(lambda:GeometryObservationSession(m,qa,wrong_spec))
    reverse=list(qa.address);reverse[4],reverse[6]=reverse[6],reverse[4]
    fail['reversed_role_direction']=refused(lambda:GeometryObservationSession(m,qa,replace(sa,packets=(_probe(tuple(reverse)).wire(),))))
    fail['detached_equal_geometry']=refused(lambda:g.validate(replace(o),m,qa,sa))
    fail['detached_equal_spec']=refused(lambda:g.validate(o,m,qa,replace(sa)))
    altered=dict(policy_row);altered['empty']=dict(policy_row['empty']);altered['empty']['policy']=dict(policy_row['empty']['policy'],stock_event='10:0:'+'0'*64)
    fail['altered_policy_event']=refused(lambda:compare_archived_policy(g,o,**(args|dict(archive_row=altered))))
    fail['substituted_native_owner_archive_label']=refused(lambda:compare_archived_policy(g,o,**(args|dict(experiment_owner=policy_row['native_seed']+1))))
    fail['archived_cannot_be_live']=refused(lambda:compare_live_input(g,o,result,policy_row['empty']['policy'],memory=m,qualified=qa,spec=sa,adapter=None,reader=None,results=(),activation=None))
    # Foreign independent owner has same carrier but different source proof;
    # live scope object and explicit archival proof both refuse substitution.
    foreign=KnowledgeBody('measurement-foreign',[a,b,'sensor'],{'sense':EXTERNAL_ROLES});record(foreign,'obs-'+a,a,states[a]);record(foreign,'obs-'+b,b,states[b]);fm=Memory.acquire(foreign,('sense',),width=m.width,seed=m.seed)
    fq=QualifiedPacket.issue(fm,qa.address);fs=spec_for(fq,labels);fg=GeometryObservationSession(fm,fq,fs);fo=fg.observation
    assert fo.carrier_sha==o.carrier_sha and fo.source_proof!=o.source_proof and fo.owner!=o.owner
    fail['foreign_same_carrier_live_scope']=refused(lambda:g.validate(o,fm,fq,fs))
    fail['foreign_same_carrier_archived_proof']=refused(lambda:compare_archived_policy(fg,fo,**(args|dict(memory=fm,qualified=fq,spec=fs))))
    # Same-value native source proof revision stales old live observation and
    # archived policy comparison even though direct coordinate/carrier exact.
    record(body,'obs-'+a,a,states[a],revision=1);m2=m.refresh();q1=QualifiedPacket.issue(m2,qa.address);s1=spec_for(q1,labels);g1=GeometryObservationSession(m2,q1,s1);o1=g1.observation
    assert o1.direct_coordinate==o.direct_coordinate and o1.carrier_sha==o.carrier_sha and o1.source_proof!=o.source_proof
    fail['stale_geometry_after_source_revision']=refused(lambda:g.validate(o,m,qa,sa))
    fail['same_value_new_proof_archived']=refused(lambda:compare_archived_policy(g1,o1,**(args|dict(memory=m2,qualified=q1,spec=s1))))
    return dict(source_seed=source_seed,fresh=asdict(o),other_directed_source_same_anchor=asdict(alt),archived_policy_compatibility=asdict(result),archived_distinct_source_policy=asdict(second),foreign_same_carrier=asdict(fo),same_value_revision=asdict(o1),known_positive_page_carrier_matches=False,refusals=fail,native_ticks_added=0)


def run():
    before={n:sha(p)for n,p in ARCHIVES.items()};pos_sha=sha(POSITIVE);archives={n:json.loads(p.read_bytes())for n,p in ARCHIVES.items()};positive=positive_archive(POSITIVE)
    rows=[run_pair(row['source_seed'],row,positive)for row in archives[15]['rows']]
    collisions=archive_collisions(archives);assert len(collisions)>=3
    assert all(sha(ARCHIVES[n])==v for n,v in before.items())and sha(POSITIVE)==pos_sha
    return dict(rows=rows,event_key_collisions=collisions,positive_archive=positive,archive_sha256=before,positive_archive_unchanged=True,live_positive_owner_found=False,live_positive_path_qualified=False,native_ticks_added=0,training_performed=False,execution_permitted=False,joined_authority=False)


if __name__=='__main__':print(json.dumps(run(),allow_nan=False))
