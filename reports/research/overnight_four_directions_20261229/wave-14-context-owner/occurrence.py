"""Diagnostic observed conditional occurrences on actual native deduplicated payloads."""
from collections import defaultdict,Counter
import copy,hashlib
from conditional import kbytes,history_key,score_parts
from literal_ledger import snapshot,row_fingerprint,source_from_key
from witness import validated
class OccurrenceIndex:
    def __init__(self,h,vocab,occurrences):
        self.vocab=vocab;resident,self.version=snapshot(h);self.owners={};self.counts=defaultdict(set)
        verify=h.check_language_owner_addresses([(i,ep,eid) for eid,(i,ep) in resident.items()])
        for w in occurrences:
            eid=w['eid'];i,ep=resident[eid];src,_=source_from_key(vocab,ep[5]['key'])
            hist=validated(w['history'],w['onset'],vocab)
            if (hist is None or not verify[i] or src!=w['source'].encode() or w['key']!=ep[5]['key'] or
                not w['terminal_store_observed'] or w['classification'] not in ('accepted','exact_duplicate_refused') or
                row_fingerprint(ep)!=w['fingerprint']):raise ValueError('bad occurrence')
            k=kbytes(w['source'],hist)
            self.owners.setdefault(eid,[]).append((k,dict(source_code=w['source_code'],history_codes=w['history_codes']),w['fingerprint']))
            self.counts[k].add(eid)
        if set(self.owners)!=set(resident):raise ValueError('incomplete owner namespace')
        self.counts={k:len(ids) for k,ids in self.counts.items()}
    def rank(self,source,history,k=5,weight=.6):
        return sorted(((max(s+weight*h for _,row,_ in v for s,h in (score_parts(row,source,history),)),eid) for eid,v in self.owners.items()),key=lambda x:(-x[0],x[1]))[:k]
    def admit(self,h,source,rows,onset,candidates):
        try:resident,version=snapshot(h)
        except (ValueError,TypeError,KeyError,IndexError):return None,'stale'
        if version!=self.version:return None,'stale'
        hist=validated(rows,onset,self.vocab)
        if hist is None:return None,'invalid_observation'
        k=kbytes(source,hist);n=self.counts.get(k,0)
        if n!=1:return None,'unknown' if n==0 else 'ambiguous'
        eligible=[]
        for eid in dict.fromkeys(candidates):
            if eid not in resident or eid not in self.owners:continue
            i,ep=resident[eid];matching=[r for r in self.owners[eid] if r[0]==k]
            if not matching:continue
            if any(row_fingerprint(ep)!=r[2] for r in matching) or not h.check_language_owner_addresses([(i,ep,eid)])[i]:return None,'stale_candidate'
            eligible.append(eid)
        return (eligible[0],'admitted_observed_association') if len(eligible)==1 else (None,'not_returned')
