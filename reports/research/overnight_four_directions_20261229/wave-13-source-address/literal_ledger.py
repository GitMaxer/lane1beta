"""Research literal source receipt gate: count-only ambiguity, fail closed on stale owner state."""
from collections import Counter
import hashlib,json
from layout import raw
from probe import sha
def digest(b):return hashlib.sha256(b).hexdigest()
def source_from_key(vocab,key):
    if not isinstance(key,str):raise ValueError('key')
    try:ids=[int(x) for x in key.split(':')]
    except ValueError as exc:raise ValueError('invalid native key') from exc
    if ids.count(-1)!=1:raise ValueError('nonunique source boundary')
    source=ids[:ids.index(-1)]
    if not source:raise ValueError('empty source')
    b=raw(vocab,source)
    if not b.startswith(b' '):raise ValueError('missing literal prefix')
    b=b[1:];b.decode('utf-8','strict')
    return b,tuple(source)
def row_fingerprint(ep):
    p=ep[5]
    return (str(p['key']),tuple(sha(v) for v in (*ep[:3],p['query_context'])),digest(json.dumps(p.get('learning_receipt',{}),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()))
def snapshot(h):
    rows={}
    for i,ep in enumerate(h.episodes):
        if len(ep)<6 or not isinstance(ep[5],dict) or 'dht_episode_id' not in ep[5]:raise ValueError('unattested resident owner')
        eid=ep[5]['dht_episode_id']
        if eid in rows:raise ValueError('duplicate resident owner')
        rows[eid]=(i,ep)
    d=h.vsa_dht
    if set(rows)!=set(d.episodes_vsa) or set(rows)!=set(d.episode_slot_codes):raise ValueError('resident/DHT disagreement')
    # Check key and canonical source membership for ALL owners; do not map
    # query source to an ID. Full scan is conservative diagnostic (production
    # would need atomic mutation epoch and incremental counts).
    state=tuple((eid,ep[5]['key'],d.episode_slot_codes[eid],d.episodes_vsa[eid]) for eid,(_,ep) in sorted(rows.items()))
    return rows,(tuple(d.role_codes),state)
class LiteralLedger:
    def __init__(self,h,vocab,witnesses):
        self.vocab=vocab;rows,self.version=snapshot(h)
        # A witness is actual admitted literal source text independent of
        # key reconstruction. No inferred legacy source is admitted.
        if set(rows)!=set(witnesses):raise ValueError('incomplete literal namespace')
        verified=h.check_language_owner_addresses([(i,ep,eid) for eid,(i,ep) in rows.items()])
        self.receipts={};self.counts=Counter()
        for eid,(i,ep) in rows.items():
            b,source=source_from_key(vocab,ep[5]['key'])
            if not verified[i] or b!=witnesses[eid].encode('utf-8','strict'):raise ValueError('invalid admitted source')
            self.receipts[eid]=(digest(b),b,row_fingerprint(ep))
            self.counts[digest(b)]+=1
    def admit(self,h,text,candidates):
        try:rows,version=snapshot(h)
        except (ValueError,TypeError,KeyError,IndexError):return None,'stale'
        if version!=self.version:return None,'stale'
        b=text.encode('utf-8','strict');key=digest(b);n=self.counts.get(key,0)
        if n!=1:return None,'unknown' if n==0 else 'ambiguous'
        eligible=[]
        for eid in dict.fromkeys(candidates):
            if eid not in rows or eid not in self.receipts:continue
            i,ep=rows[eid];r=self.receipts[eid]
            if r[0]!=key or r[1]!=b:continue
            if row_fingerprint(ep)!=r[2] or not h.check_language_owner_addresses([(i,ep,eid)])[i]:return None,'stale_candidate'
            eligible.append(eid)
        return (eligible[0],'admitted') if len(eligible)==1 else (None,'not_returned')
