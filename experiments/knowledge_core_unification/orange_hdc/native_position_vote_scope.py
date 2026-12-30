"""Research-only native source/position-bound cue, no decoder score or answer access."""
from contextlib import contextmanager
from unittest.mock import patch
import hashlib,copy
from native_flat_scope import require,t_sha
from ziwago.organism.trainer_handoff import data_sha256
from position_bound_votes import projection

class PositionVoteScope:
    def __init__(self,adapter,enabled):
        require(type(enabled)is bool and adapter.mode=='bound','matched source-bound native observation')
        self.adapter=adapter;self.enabled=enabled;self.rows=[];self.witness={w['episode_id']:w for w in adapter.witnesses}
    def exact_current_payloads(self,positive,proof):
        a=self.adapter;core=a.core;bridge=a.bridge;ep=core.life.hippo.episodic
        q=bridge.declared[proof['source_id']];key=q.key+(q.context.literal,q.operation)
        out={}
        for i in positive:
            require(i in self.witness and i in a.roster and a.roster[i]['key']==key,'all positive recall belongs to actual same semantic slot')
            w=self.witness[i];s=w['source'];sid=s['source_id'];src=bridge.declared[sid];cue,ctx=bridge.query[sid]
            require(bridge.query_registry.current(cue) and bridge.query_registry.current(ctx) and cue.revision==s['revision'] and hashlib.sha256(src.raw).hexdigest()==s['raw_sha'] and list(core.encode_text(src.prompt))==s['source_bpe'],'historical source remains current')
            status,f=bridge.fact_registry.qualify(bridge.query_registry,cue,ctx,src.operation)
            require(status=='QUALIFIED' and f is not None,'current independent row fact')
            try:
                require(bridge.fact_registry.current(f,bridge.query_registry,cue,ctx,src.operation) and f.evidence_digest==s['fact_evidence']==proof['fact_evidence'] and f.fact_epoch==s['fact_epoch']==proof['fact_epoch'],'exact current fact and source identity')
            finally:bridge.fact_registry.release(f)
            rows=[(j,r,i)for j,r in enumerate(ep.episodes)if len(r)>5 and isinstance(r[5],dict)and r[5].get('dht_episode_id')==i]
            require(len(rows)==1 and ep.check_language_owner_addresses(rows)=={rows[0][0]:True},'actual unique physical owner row')
            _,r,_=rows[0];payload=r[5]
            require(data_sha256(payload)==w['payload_sha'] and data_sha256(r[:5])==w['physical_row_sha'] and t_sha(payload['query'].detach().float().flatten())==s['selected_sha'],'exact historical physical payload')
            out[i]=payload
        a.verify_rows(ep.vsa_dht);require(a.current()==proof,'exact active query at positional evidence boundary')
        return out
    @contextmanager
    def scope(self):
        a=self.adapter;core=a.core;hippo=core.life.hippo;old=hippo.language_evidence
        def call(out,query,prefix,*,return_diagnostics=False,capture_vote_ancestry=False):
            if a.bridge.active is None or return_diagnostics is not True:
                return old(out,query,prefix,return_diagnostics=return_diagnostics,capture_vote_ancestry=capture_vote_ancestry)
            proof=a.current();votes,status,diag=old(out,query,prefix,return_diagnostics=True,capture_vote_ancestry=True)
            row=dict(source=a.bridge.active.source_id,physical_tick=core.chemistry.tick,hippo_tick=hippo.tick_n,prefix=list(prefix),native_votes=dict(votes),native_ancestry=copy.deepcopy(diag.get('vote_owner_episode_ids',{})),native_winners=copy.deepcopy(diag.get('vote_winning_episode_ids',{})),projection_enabled=self.enabled,projected_votes=None,status='not_admitted')
            returned=votes
            if proof is not None and votes:
                try:
                    ids=diag['recalled_episode_ids'];ret=hippo._language_recall
                    tick=ret[0]if diag['retained_previous_tick'] else hippo.tick_n
                    observed=[r for r in a.last_recall.get(tick,())if r['source']==proof['source_id'] and r['returned']==ids]
                    require(len(observed)==1,'unique observed native same-source recall ancestry')
                    positive={c['dht_episode_id']for c in diag['episode_comparisons']if c.get('status')=='positive'}
                    payloads=self.exact_current_payloads(positive,proof)
                    proposed,ancestry=projection(votes,diag,prefix,payloads)
                    require(proposed and a.current()==proof,'nonempty current native position evidence')
                    self.exact_current_payloads(positive,proof)
                    row.update(projected_votes=proposed,projected_ancestry=ancestry,status='qualified_shadow' if not self.enabled else 'qualified_position_return',recall_tick=tick)
                    if self.enabled:returned=proposed
                except (ValueError,RuntimeError,TypeError,KeyError,AttributeError)as e:row.update(status='refused_projection',reason=str(e))
            elif proof is None:row['status']='no_current_source'
            else:row['status']='no_native_positive_votes'
            self.rows.append(row)
            # Original diagnostic schema is retained by default; all additional evidence is detached.
            diag=copy.deepcopy(diag)
            if returned is not votes:
                diag['positive_vote_count']=len(returned)
                diag['vote_owner_episode_ids']=row['projected_ancestry']
                diag['vote_winning_episode_ids']={t:[i for i in row['projected_ancestry'][t] if any(c['dht_episode_id']==i and c['strength']==returned[t] for c in diag['episode_comparisons'] if c.get('status')=='positive')]for t in returned}
            if not capture_vote_ancestry:
                diag.pop('vote_owner_episode_ids',None);diag.pop('vote_winning_episode_ids',None)
            return returned,status,diag
        with patch.object(hippo,'language_evidence',call):yield self
