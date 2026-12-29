"""Count-only role-frame admission from actual independent writer witnesses.
Frame similarity only selects candidates, never a response or authority alone.
"""
import hashlib
from collections import Counter
from frame import witness,canonical,key
from literal_ledger import snapshot,row_fingerprint,source_from_key
from witness import validated
from event_receipt import event_key
from context_live import ref_code
from packed import WIDTH
from layout import exact,raw

class RoleScope:
    def __init__(self,c,h,hf,owners,event_mode=False):
        self.vocab=c._id_to_token_raw;self.hf=hf;self.c=c;self.event_mode=event_mode;resident,self.version=snapshot(h);assert set(resident)==set(owners)
        verified=h.check_language_owner_addresses([(i,e,eid) for eid,(i,e) in resident.items()]);self.owners={};self.counts=Counter();self.literal_counts=Counter();self.control_receipts={};self.frames={}
        for eid,(i,e) in resident.items():
            u=dict(owners[eid]);source,source_ids=source_from_key(self.vocab,e[5]['key']);assert source==u['source'].encode() and verified[i] and row_fingerprint(e)==u['fingerprint']
            if u['history'] is None:
                self.control_receipts[eid]=(u['source'],u['fingerprint']);self.literal_counts[u['source']]+=1;self.owners[eid]=u;continue
            hist=self.key(u['history'],u['onset']);assert hist is not None
            frame,why=self.resolve_frame(u['source'],u['history'],u['onset'],list(source_ids));assert why in ('witnessed_structural_frame','independently_witnessed_roles') and frame['frame']==tuple(u['declared_frame'])
            # This explicit annotation is independent of the response label and stored source grammar.
            k=key(frame['frame'],hist);d=hashlib.sha256(k).hexdigest();self.counts[d]+=1
            u.update(source_code=ref_code(c,hf,canonical(frame['frame'])),frame=frame);self.frames[eid]=(d,k,u['fingerprint'],frame['frame']);self.owners[eid]=u
    def resolve_frame(self,text,rows=None,onset=None,ids=None):
        return witness(text,self.vocab,self.c.encode_text(text) if ids is None else ids)
    def key(self,history,onset):
        try:return event_key(history,onset,self.vocab) if self.event_mode else validated(history,onset,self.vocab)
        except (ValueError,TypeError,KeyError,UnicodeError,IndexError):return None
    def source_code(self,c,hf,text):
        f,r=witness(text,self.vocab,c.encode_text(text))
        return ref_code(c,hf,canonical(f['frame']) if f is not None else text)
    def rank(self,source,history,k=5):
        # Scoring only source role/frame geometry + actual ordered prior observation codes.
        rs=[]
        for eid,w in self.owners.items():
            s=1-(source^w['source_code']).bit_count()/WIDTH;hc=0. if history is None or w['history_codes'] is None else 1-sum((a^b).bit_count() for a,b in zip(w['history_codes'],history))/(2*WIDTH)
            rs.append((s+.6*hc,eid,s,hc))
        return sorted(rs,key=lambda x:(-x[0],x[1]))[:k]
    def admit(self,h,text,rows,onset,candidates,unconditional=False):
        try:resident,version=snapshot(h)
        except (ValueError,TypeError,KeyError,IndexError):return None,'stale'
        if version!=self.version:return None,'stale'
        if unconditional:
            if self.literal_counts.get(text,0)!=1:return None,'unconditional_missing_or_ambiguous'
            keys=self.control_receipts;found=[]
            for eid in dict.fromkeys(candidates):
                if eid not in resident or eid not in keys:continue
                s,fp=keys[eid]
                if s!=text:continue
                i,e=resident[eid]
                if fp!=row_fingerprint(e) or not h.check_language_owner_addresses([(i,e,eid)])[i]:return None,'stale_candidate'
                found.append(eid)
            return (found[0],'unconditional_admitted') if len(found)==1 else (None,'not_returned')
        f,reason=self.resolve_frame(text,rows,onset)
        if f is None:return None,reason
        hist=self.key(rows,onset);k=key(f['frame'],hist)
        if k is None:return None,'missing_or_gap'
        d=hashlib.sha256(k).hexdigest();n=self.counts.get(d,0)
        if n!=1:return None,'unknown' if n==0 else 'ambiguous'
        found=[]
        for eid in dict.fromkeys(candidates):
            if eid not in self.frames or eid not in resident:continue
            ff=self.frames[eid]
            if ff[:2]!=(d,k):continue
            i,e=resident[eid]
            if ff[2]!=row_fingerprint(e) or not h.check_language_owner_addresses([(i,e,eid)])[i]:return None,'stale_candidate'
            found.append(eid)
        return (found[0],'admitted') if len(found)==1 else (None,'not_returned')
    def frame_proof(self,text,eid,rows=None,onset=None):
        f,reason=self.resolve_frame(text,rows,onset);w=self.frames.get(eid)
        if f is None or w is None or f['frame']!=w[3]:return None
        # Query and historical frame reference are separately computed from *source roles*, not owner payload.
        # Exact deterministic structural normalization is the declared equivalence; no raw native cosine claim.
        a=self.c.compute_stimulus_vec64(exact(' '+canonical(f['frame'])))
        b=self.c.compute_stimulus_vec64(exact(' '+canonical(w[3])))
        import torch
        if not torch.equal(a,b):return None
        return dict(frame=f['frame'],source_sha=f['source_sha'],agent_span=f['agent_span'],patient_span=f['patient_span'],independent_prior_witness=f.get('independent_prior_witness'),similarity=float(torch.nn.functional.cosine_similarity(a,b,dim=0)),same_reference=True)
