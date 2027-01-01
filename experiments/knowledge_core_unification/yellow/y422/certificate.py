"""Detached physical read receipt, bound to exact raw owner/route/event evidence.
Does not authorize live action, continuation, or proof of language.
"""
from __future__ import annotations
import hashlib,json
from ..y410.latch import fit,decide

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()

def make(prefix,full,*,owner,manifest,raw_pin,plan,stale=False):
    n=len(prefix['rows']);stop=prefix.get('stop');route=prefix['resolved'];source=route['key'][5];ctx=prefix['context']
    if n<1 or n>8 or prefix['rows']!=full['rows'][:n]:raise ValueError('physical prefix mismatch')
    for key in ('source','context','mode','snapshot','resolved','drive_source','drive','ids','cue_input','input'):
        if prefix[key]!=full[key]:raise ValueError('matched route mismatch')
    if prefix['source']!=source or prefix['snapshot']!='trained_calibrated':raise ValueError('source or snapshot mismatch')
    expected=manifest['truth'][ctx][source]
    if route['key']!=expected['key'] or route['proof']!=expected['proof'] or route['pins']!=expected['pins']:raise ValueError('source receipt mismatch')
    if prefix['kind']!=('stale' if stale else 'early'):raise ValueError('wrong execution class')
    # The proof is of observed known-route response. No authorization from
    # blind winner alone, wrong-address drive, sham allocation or stale data.
    if prefix['mode']!='cal_keyed' or prefix['drive_source']!=source or prefix['drive'] is None or stop is None:return None
    if stale:return None  # intentionally diagnostic, never current certificate
    observed=decide(prefix['rows'],plan)
    if observed['winner']!=source or observed['tick']!=n or stop['actual_tick']!=n or stop['stale'] is not False or stop['observed_tick']!=n or stop['candidate']!=source or observed['previous_active_tick']!=stop['previous_active_tick']:raise ValueError('event certificate mismatch')
    clocks=[r['tick'] for r in prefix['rows']]
    if any(type(t) is not int for t in clocks) or any(t+1!=u for t,u in zip(clocks,clocks[1:])):raise ValueError('event clock')
    for t in (observed['previous_active_tick'],observed['tick']):
        if prefix['rows'][t-1]['current_events']<=0 or not any(len(prefix['drive'][i])>0 and manifest['amplitudes'][i]>0 for i in prefix['rows'][t-1]['active']):raise ValueError('missing current physical drive evidence')
    payload=dict(version='Y422-1',owner=owner,initial_owner=manifest['owner'],source=source,context=ctx,memory256=manifest['memory256'],memory512=manifest['memory512'],route=route,token_ids_sha256=sha(canonical(prefix['ids'])),input_sha256=prefix['input']['sha256'],raw_sha256=raw_pin['sha256'],raw_bytes=raw_pin['size'],prefix_sha256=sha(canonical(prefix['rows'])),start_clock=clocks[0]-1,end_clock=clocks[-1],previous_active_clock=clocks[observed['previous_active_tick']-1],physical_ticks=n,execution_permitted=False,post_prefix_owner_state_sealed=False)
    return dict(payload=payload,sha256=sha(canonical(payload)))

def verify_binding(receipt,expected,*,expected_receipt_sha256=None):
    """Legacy subset binding is diagnostic only; supply an independently held
    full receipt digest to bind every metadata field against re-hashing."""
    if type(receipt) is not dict or set(receipt)!={'payload','sha256'}:raise ValueError('receipt type')
    p=receipt['payload'];
    if type(p) is not dict or sha(canonical(p))!=receipt['sha256'] or p.get('execution_permitted') is not False or p.get('post_prefix_owner_state_sealed') is not False:raise ValueError('receipt integrity/authority')
    if expected_receipt_sha256 is not None and (type(expected_receipt_sha256) is not str or len(expected_receipt_sha256)!=64 or expected_receipt_sha256!=receipt['sha256']):raise ValueError('external full receipt mismatch')
    required=('owner','memory256','memory512','route','token_ids_sha256','raw_sha256','raw_bytes','prefix_sha256','end_clock')
    if type(expected) is not dict or set(expected)!=set(required) or any(expected[k]!=p.get(k) for k in required):raise ValueError('external binding mismatch')
    return False # no permission to operate even if every binding matches

def evaluate(raw,name,pin):
    if len(raw)!=pin['size'] or sha(raw)!=pin['sha256']:raise ValueError('external capture pin')
    c=json.loads(raw)['capture'];m=c['manifest'];a=c['arms']['factor'];s=a['probe_subjects'];full={(r['source'],r['mode']):r for r in a['read']};plan=fit({r['source']:r['rows'] for r in a['prototypes'] if r['mode']=='cal_keyed'});cert=[];refused=0
    for field in ('early','stale'):
        for r in a[field]:
            v=make(r,full[r['source'],r['mode']],owner=a['owner'],manifest=m,raw_pin=pin,plan=plan,stale=field=='stale')
            if v is None:refused+=1;continue
            p=v['payload'];expected={k:p[k] for k in ('owner','memory256','memory512','route','token_ids_sha256','raw_sha256','raw_bytes','prefix_sha256','end_clock')};assert verify_binding(v,expected) is False;cert.append(v)
    return dict(name=name,seed=m['seed'],certificates=cert,refused=refused,execution_permitted=False)
