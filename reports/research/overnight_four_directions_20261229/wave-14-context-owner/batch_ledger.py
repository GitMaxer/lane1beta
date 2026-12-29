"""One checked live snapshot per synchronous batch of candidate proposals."""
from conditional import history_key,kbytes
from literal_ledger import snapshot,row_fingerprint
import hashlib
def admit_many(ledger,h,text,rows,onset,rankings):
    """Same guard contract as Ledger.admit, no runtime mutation or concurrent guarantee."""
    def all_(reason):return {name:(None,reason) for name in rankings}
    try:resident,version=snapshot(h)
    except (ValueError,TypeError,KeyError,IndexError):return all_('stale')
    if version!=ledger.version:return all_('stale')
    hist=history_key(rows,onset);key=kbytes(text,hist)
    if key is None:return all_('missing_or_gap')
    dig=hashlib.sha256(key).hexdigest();n=ledger.counts.get(dig,0)
    if n!=1:return all_('unknown' if n==0 else 'ambiguous')
    wanted=set(eid for ids in rankings.values() for eid in dict.fromkeys(ids) if eid in resident and eid in ledger.receipts and ledger.receipts[eid][:2]==(dig,key))
    good={};stale=set()
    for eid in wanted:
        i,ep=resident[eid];r=ledger.receipts[eid]
        if row_fingerprint(ep)!=r[2]:stale.add(eid)
        else:good[eid]=(i,ep,eid)
    validity=h.check_language_owner_addresses(list(good.values()))
    stale.update(eid for eid,(i,_,_) in good.items() if not validity.get(i,False))
    result={}
    for name,ids in rankings.items():
        matches=[eid for eid in dict.fromkeys(ids) if eid in wanted]
        if any(eid in stale for eid in matches):result[name]=(None,'stale_candidate')
        elif len(matches)==1:result[name]=(matches[0],'admitted')
        else:result[name]=(None,'not_returned')
    return result
