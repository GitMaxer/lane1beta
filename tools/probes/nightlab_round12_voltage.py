"""Offline byte-exact receipt for actual active-zone post-step voltage samples.

No runtime hook or schema change. Inactive columns are explicitly unobserved.
The voltage attribution row samples are distinct from raw physical voltages
and from the observer's full D/A/S contribution tensors.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
import inspect
import textwrap
import json
import math
import struct
import sys
import zlib
from dataclasses import replace

import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree

DTYPES={str(d):d for d in (torch.float16,torch.bfloat16,torch.float32,torch.float64,
                           torch.int16,torch.int32,torch.int64,torch.uint8,torch.bool)}
MAX_BYTES=128*1024*1024
MAGIC=b'VOLT12\0'


def raw_bytes(t):
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def pack(meta,tensors):
    payload=[];fields=[]
    for name,t in sorted(tensors.items()):
        if str(t.dtype) not in DTYPES:raise ValueError('unsupported dtype')
        raw=raw_bytes(t)
        fields.append(dict(name=name,dtype=str(t.dtype),shape=list(t.shape),
                           bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
        payload.append(raw)
    header=json.dumps(dict(meta=meta,fields=fields,byteorder=sys.byteorder),sort_keys=True,separators=(',',':')).encode()
    raw=b''.join(payload)
    if len(raw)>MAX_BYTES:raise ValueError('receipt exceeds offline limit')
    return MAGIC+struct.pack('>I',len(header))+header+zlib.compress(raw,6),len(raw),len(header)


def unpack(blob):
    if not blob.startswith(MAGIC) or len(blob)<len(MAGIC)+4:raise ValueError('bad receipt magic')
    n=struct.unpack_from('>I',blob,len(MAGIC))[0];start=len(MAGIC)+4
    if n>MAX_BYTES or n>len(blob)-start:raise ValueError('bad header length')
    header=json.loads(blob[start:start+n])
    if header.get('byteorder')!=sys.byteorder:raise ValueError('unsupported tensor byte order')
    total=0;names=set()
    for f in header['fields']:
        if f['name'] in names:raise ValueError('duplicate field')
        names.add(f['name'])
        if f['dtype'] not in DTYPES or any(type(v) is not int or v<0 for v in f['shape']):
            raise ValueError('bad tensor geometry')
        expected=math.prod(f['shape'])*torch.empty((),dtype=DTYPES[f['dtype']]).element_size()
        if type(f['bytes']) is not int or expected!=f['bytes']:raise ValueError('bad field size')
        total+=f['bytes']
        if total>MAX_BYTES:raise ValueError('receipt exceeds offline limit')
    decoder=zlib.decompressobj()
    raw=decoder.decompress(blob[start+n:],total+1)
    if len(raw)!=total or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError('invalid compressed payload length')
    tensors={};offset=0
    for f in header['fields']:
        buf=raw[offset:offset+f['bytes']];offset+=f['bytes']
        if hashlib.sha256(buf).hexdigest()!=f['sha256']:raise ValueError('field digest mismatch')
        dtype=DTYPES[f['dtype']]
        tensors[f['name']]=(torch.frombuffer(bytearray(buf),dtype=torch.uint8).view(dtype).reshape(f['shape'])
                            if buf else torch.empty(f['shape'],dtype=dtype))
    return header['meta'],tensors


def capture(core,frame):
    """Call immediately after the physical tick, before any future mutation."""
    m=core.moe_cortex
    if frame.tick_id!=core.chemistry.tick or frame.tick_id!=m.global_clock_tick:
        raise ValueError('not the current physical tick')
    active=list(frame.active_zone_ids)
    if set(frame.voltage_rows)!=set(active):raise ValueError('missing active zone')
    tensors={'zone_spikes':frame.spikes_by_zone.detach().cpu().clone(),
             'zone_weights':frame.zone_weights.detach().cpu().clone()}
    counts={}
    for z in active:
        prefix=f'zone/{z}/'
        p=m.columns[z].pyr
        for key in ('v_d','v_a','v_s'):
            tensors[prefix+'physical/'+key]=getattr(p,key).detach().cpu().clone()
        ids,now,past,rotated=frame.voltage_rows[z]
        if not torch.equal(ids,(frame.spikes_by_zone[z,0]>0).nonzero().flatten()):
            raise ValueError('sample IDs disagree with actual spikes')
        counts[str(z)]=len(ids)
        for key,value in zip(('ids','now','past','rotated'),(ids,now,past,rotated)):
            tensors[prefix+'sample/'+key]=value.detach().cpu().clone()
        obs=m._query_integration[z]
        if obs['tick']!=frame.tick_id:raise ValueError('observer tick mismatch')
        for k in ('d','a','s'):
            tensors[prefix+'full_attribution/'+k]=obs[k].detach().cpu().clone()
    meta=dict(tick=frame.tick_id,active=active,unobserved=sorted(set(range(m.n_columns))-set(active)),
              spike_row_counts=counts,physical_voltage_phase='post_step_reset',
              attribution_phase='post_step_observer_state',sample_phase='pre_reset_contributions')
    return meta,tensors


@contextmanager
def exact_prior_capture():
    """Restore the pre-fix statement for a controlled native A/B run only."""
    from ziwago.cortex import column as mod
    cls=mod.CorticalColumn;old=cls.step
    source=textwrap.dedent(inspect.getsource(old))
    first=source.index("        try:\n            contact_weight = self.w_ff.borrow_drive_weight()")
    last=source.index("    g_ampa =",first)
    source=source[:first]+"        contact_weight = self.w_ff.borrow_drive_weight()\n"+source[last:]
    env=dict(vars(mod))
    exec(compile(source,'<prior exact contact borrow>','exec'),env)
    cls.step=env['step']
    try:yield
    finally:cls.step=old


def schedule(capture_on=True,seed=314,silent=True):
    from test_scco_integration import reduced
    core=reduced(seed=seed,zones=3,width=32)
    m=core.moe_cortex
    if capture_on:m._query_integration={};m.capture_cell_contacts=True
    for c in m.columns:c.pyr.cfg.stochastic=False
    out=[]
    for i in range(8):
        if i in (2,4,7):
            for c in m.columns:c.pyr.v_s.fill_(30.);c.pyr.refr.zero_()
        if i==6:core.chemistry.request_sleep()
        x=torch.zeros(64) if silent and i in (0,1,3,7) else torch.ones(64)*((i+1)/8)
        f=core.life.tick(core,x,route_lock_ids=[i%3,(i+1)%3]).zone_event_frames[0]
        record=dict(tick=f.tick_id,physical_frame=data_sha256(export_runtime_tree(
            replace(f,voltage_rows=None,cell_contacts=None,cell_source_mass=None))))
        state=core.export_runtime_state()
        if capture_on:
            record['full_observer_state']=data_sha256(state)
            record['full_observer_frame']=data_sha256(export_runtime_tree(f))
        attrs=state['moe_cortex']['state']['attributes']
        # Only the two explicitly requested observer fields are excluded from
        # this comparison, never a production guard or a physical state field.
        attrs.pop('_query_integration',None);attrs.pop('capture_cell_contacts',None)
        record['physical_state']=data_sha256(state)
        if capture_on:
            meta,tensors=capture(core,f)
            packet,n,header=pack(meta,tensors)
            new_meta,new_tensors=unpack(packet)
            d1=data_sha256({'meta':meta,'tensors':tensors})
            d2=data_sha256({'meta':new_meta,'tensors':new_tensors})
            if d1!=d2:raise ValueError('roundtrip lost bytes')
            record.update(meta=meta,input_nonzero=int(torch.count_nonzero(x)),
                          sample_now_nonzero=sum(int(torch.count_nonzero(t)) for k,t in tensors.items() if k.endswith('/sample/now')),
                          sample_past_nonzero=sum(int(torch.count_nonzero(t)) for k,t in tensors.items() if k.endswith('/sample/past')),
                          raw_tensor_bytes=n,header_bytes=header,packed_bytes=len(packet),
                          exact_receipt_sha=d1,packet_sha=hashlib.sha256(packet).hexdigest(),
                          sample_bytes=sum(len(raw_bytes(t)) for k,t in tensors.items() if '/sample/' in k),
                          full_attribution_bytes=sum(len(raw_bytes(t)) for k,t in tensors.items() if '/full_attribution/' in k),
                          physical_voltage_bytes=sum(len(raw_bytes(t)) for k,t in tensors.items() if '/physical/' in k))
        out.append(record)
    return out


if __name__=='__main__':
    receipts=schedule(True);controls=schedule(False)
    paired=[all(a[k]==b[k] for k in ('tick','physical_frame','physical_state')) for a,b in zip(receipts,controls)]
    with exact_prior_capture():
        try:
            schedule(True)
        except RuntimeError as err:
            prior_cold_failure=str(err)
        else:
            raise RuntimeError('Expected prior cold capture defect not reproduced')
        ordinary_prior=schedule(True,silent=False)
    ordinary_after=schedule(True,silent=False)
    ordinary_exact=[all(a[k]==b[k] for k in ('full_observer_state','full_observer_frame','exact_receipt_sha'))
                    for a,b in zip(ordinary_prior,ordinary_after)]
    result=dict(prior_cold_failure=prior_cold_failure,ordinary_prior_candidate_exact=ordinary_exact,
                ordinary_candidate=ordinary_after,torch=torch.__version__,device='cpu',receipts=receipts,exact_physical_parity=paired,
                totals={k:sum(r[k] for r in receipts) for k in ('raw_tensor_bytes','header_bytes','packed_bytes',
                       'sample_bytes','full_attribution_bytes','physical_voltage_bytes')})
    print(json.dumps(result,indent=2,allow_nan=False))
