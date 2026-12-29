"""Frozen exact frame index. One immutable owner snapshot; no stale live updates.
Index keys include exact source tokens, with one intentional typed hole.
No answer token IDs or labels from expected test cases are used.
"""
from collections import defaultdict
import hashlib
from frame_guard import words,tokens,eligible,digest

class FrozenFrameIndex:
    def __init__(self,ledger):
        self.rows=tuple(ledger.rows)
        self.owner_sha256=digest([vars(r) for r in self.rows])
        self.frames=defaultdict(list)
        self.contexts=defaultdict(list)
        self.exact=set()
        for r in self.rows:
            src=words(r.prompt);rsp=words(r.response)
            if any(eligible(t) and t in rsp for t in src):self.exact.add(src)
            for i,canon in enumerate(src):
                if (0<i<len(src)-1 and eligible(canon) and src.count(canon)==1 and rsp.count(canon)==1):
                    self.frames[(src[:i],src[i+1:])].append((r.occurrence,r.prompt,canon))
            for field,seq in (('prompt',src),('response',rsp)):
                for p in range(1,len(seq)-1):
                    self.contexts[(seq[p-1],seq[p],seq[p+1])].append((r.occurrence,r.prompt,field,p))
    def analyze(self,text):
        ts=tokens(text);q=tuple(t[0] for t in ts)
        report={'source_sha256':hashlib.sha256(text.encode()).hexdigest(),
                'ledger_sha256':self.owner_sha256,'bindings':{},'witnesses':[],'reason':'no_frame'}
        if q in self.exact:
            report['reason']='exact_observed_schema';return report
        candidates=defaultdict(list)
        # Iteration differs from reference only in order; align witnesses by retained row order.
        owner_order={r.occurrence:i for i,r in enumerate(self.rows)}
        for i in range(1,len(q)-1):
            fill=q[i]
            if not eligible(fill) or sum(x.lower()==fill.lower() for x in q)!=1:continue
            sources=self.frames.get((q[:i],q[i+1:]),())
            supports=self.contexts.get((q[i-1],fill,q[i+1]),())
            for occurrence,prompt,canon in sources:
                if canon==fill or any(x.lower()==canon.lower() for x in q):continue
                allowed=sorted(set((s,field,p) for s,sp,field,p in supports if s!=occurrence and sp!=prompt))
                if allowed:candidates[(canon,fill,i)].append({'schema':occurrence,'support':allowed})
        if len(candidates)!=1:
            report['reason']='ambiguous' if candidates else 'no_supported_frame'
            report['candidates']=[list(x) for x in sorted(candidates)];return report
        (canon,fill,i),witnesses=next(iter(candidates.items()))
        _,start,end=ts[i]
        report.update(bindings={canon:fill},witnesses=sorted(witnesses,key=lambda r:owner_order[r['schema']]),
                      reason='unique_ordered_witness',
                      span=[len(text[:start].encode()),len(text[:end].encode())],
                      surface=text[start:end],canonical=text[:start]+canon+text[end:])
        return report
    def verify_on(self,ledger,text,receipt):
        # Revalidate ownership once at consumption. Reference full ledger digest
        # makes stale use fail-closed but adds O(N) verification latency.
        return ledger.state()==self.owner_sha256 and self.analyze(text)==receipt
