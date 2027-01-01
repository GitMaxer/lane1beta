"""Per-operation scalar preimage plus exact mutation-key enforcement."""
from ..hkb.contract import require
from ..purple_hkb_compact_issuance_jan01.incidence import Incidence as Base,Delta as BaseDelta,eid

class Incidence(Base):
    def stage(self,guard):return Delta(self,guard)

class Delta(BaseDelta):
    def __init__(self,base,guard):
        self.base=base;self.guard=guard;self.sources={};self.affected=set()
        self.post_counts={};self.member_status={};self.post_lengths={};self.chart_lengths={}
        self.max_precise_preimages=0
    def capture(self,*rows):
        require(not self.post_counts and not self.member_status,"unfinished scalar preimage")
        self.guard.check_owner();coords=set();seen_events=set()
        for row in rows:
            if row is None:continue
            e=eid(row);sid=row.source;chart=row.chart_key
            coords.update((("active",None,sid),("counts",None,e),("members",None,chart),("members",chart,sid)))
            for k in self.owner._keys(row):
                coords.update((("postings",None,k),("postings",k,e)))
                hits=self.owner._postings.get(k,{})
                self.post_counts.setdefault((k,e),hits.get(e,0))
                self.post_lengths.setdefault(k,len(hits))
            members=self.owner._members.get(chart,())
            self.member_status.setdefault((chart,sid),sid in members)
            self.chart_lengths.setdefault(chart,len(members))
            if e in seen_events:continue
            seen_events.add(e)
            if e not in self.sources:self.sources[e]={p.source_id:p for p in self.base.sources.get(e,())}
            ids=self.sources[e]
            self.base_validate(e,ids)
            for source in ids:self.affected.update(self.owner._keys(self.owner._active[source][1]))
        self.max_precise_preimages=max(self.max_precise_preimages,
            len(self.post_counts)+len(self.member_status)+len(self.post_lengths)+len(self.chart_lengths))
        self.guard.tracker.authorize(coords)
    def base_validate(self,e,ids):
        from ..purple_hkb_delta_issuance_jan01.inventory import validate_event_witnesses
        validate_event_witnesses(self.owner,e,ids)
        require(self.owner._counts.get(e,0)==len(ids),"old event count disagreement")
        require(all(self.owner._active[s][0] is pin for s,pin in ids.items()),"old exact source pin disagreement")
    def touch(self,row,delta):
        e=eid(row);sid=row.source;chart=row.chart_key;ids=self.sources[e];member=(chart,sid)
        if delta==1:
            require(sid not in ids and not self.member_status[member],"duplicate incidence source")
            ids[sid]=self.owner._active[sid][0];self.member_status[member]=True
        else:
            require(sid in ids and self.member_status[member],"missing incidence source")
            del ids[sid];self.member_status[member]=False
        self.chart_lengths[chart]+=delta
        for k in self.owner._keys(row):
            pair=(k,e);prev=self.post_counts[pair];now=prev+delta
            require(now>=0,"incidence underflow")
            self.post_counts[pair]=now;self.post_lengths[k]+=(now>0)-(prev>0)
            self.affected.add(k)
    def end(self,changed):
        self.guard.check_owner()
        for (k,e),v in self.post_counts.items():
            hits=self.owner._postings.get(k,{})
            require(hits.get(e,0)==v and (e in hits)==(v>0),"changed source incidence disagreement")
        for k,count in self.post_lengths.items():
            require(len(self.owner._postings.get(k,{}))==count and (k in self.owner._postings)==(count>0),
                    "changed source incidence cardinality")
        for (chart,sid),v in self.member_status.items():
            require((sid in self.owner._members.get(chart,()))==v,"changed chart membership disagreement")
        for chart,count in self.chart_lengths.items():
            require(len(self.owner._members.get(chart,()))==count and (chart in self.owner._members)==(count>0),
                    "changed chart membership cardinality")
        self.guard.tracker.end_operation(changed)
        self.post_counts.clear();self.member_status.clear();self.post_lengths.clear();self.chart_lengths.clear()
    def validate(self):
        require(not self.post_counts and not self.member_status,"unfinished key audit")
        for e,ids in self.sources.items():
            self.base_validate(e,ids)
            for sid in ids:self.affected.update(self.owner._keys(self.owner._active[sid][1]))
        require(len(self.owner._active)==len(self.owner._atlas._sources),"unregistered source count")
    def posting(self,k):return self.owner._postings.get(k,{})
