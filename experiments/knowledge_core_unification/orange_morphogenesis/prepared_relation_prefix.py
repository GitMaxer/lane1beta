"""M311 exact adaptive prefix competition with reuse of integer partial sums.
A single locked owner-scoped read produces a candidate and verifies the
active observed inventory inside the same lock. No public caller-supplied
candidate, scores or weights. Same exact FP32 integer budget and tie handling
as RelationAtlas.scores; source counts/addresses are never returned as
fallback. Detached alternative to repeated hypotheses+qualification scans.
"""
from hashlib import sha256
import numpy as np
from .typed_semantic_microzone import RelationMicrozone,RelationCandidate,RelationReceipt

def admit_prefix(zone,role,widths,*,expected_pin,min_support=-1.,min_margin=0.):
    if type(zone)is not RelationMicrozone or type(widths)is not tuple or not widths or tuple(sorted(set(widths)))!=widths or any(type(w)is not int or not 1<=w<=zone.atlas.width for w in widths) or not np.isfinite(min_support) or not np.isfinite(min_margin) or min_margin<0:raise ValueError('bounded prefix policy')
    with zone._lock:
        if expected_pin!=zone._pin or role not in zone.atlas._roles:return None
        k=zone.role_count(role)
        if not k:return None
        atlas=zone.atlas;bound=zone._memory if zone.layout=='joint' else zone._memory[role];rolecode=atlas._roles[role];raw=np.zeros(len(atlas.ids),dtype=np.float32);start=0
        if not 0<k<len(raw):raise ValueError('bounded candidate count')
        expected=tuple(sorted(t for r,t in zone._active if r==role))
        for width in widths:
            if int(np.max(abs(bound[:width])))*width>=2**24:raise ValueError('score outside exact fp32 integer budget')
            q=(bound[start:width]*rolecode[start:width]).astype(np.float32)
            for i in range(0,len(raw),8192):raw[i:i+8192]+=atlas.key_rows(slice(i,i+8192),start,width).astype(np.float32)@q
            start=width;s=raw/width;top=np.argpartition(s,-(k+1))[-(k+1):];order=sorted(map(int,top),key=lambda j:(-float(s[j]),j));selected=order[:k];support=float(min(s[j] for j in selected));gap=support-float(s[order[k]]);targets=tuple(sorted(atlas.ids[j] for j in selected))
            if support<min_support or gap<=0 or gap<min_margin or targets!=expected:continue
            cand=RelationCandidate(zone._pin,role,width,zone.layout,targets,support,max(0.,gap));proof=tuple(sha256(repr((zone._source.raw_pin,zone._source.subject,role,t)).encode()).hexdigest() for t in targets)
            if expected_pin!=zone._pin:return None
            return RelationReceipt(cand,proof)
        return None
