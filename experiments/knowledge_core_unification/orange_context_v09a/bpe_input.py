"""Reversible native GPT-2 BPE source binding for the existing Orange address.

The existing multiaxis compiler supplies a candidate only. UKC still owns
current fact/cue authority; this adapter separately owns immutable *input
chart and literal grounding observations*, not an alternative fact ledger.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
from pathlib import Path
import json

from compiler import Compiler, Ground, Observed

TOKENIZER_SHA="5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137"
ASSET_SHA={"vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
           "merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}


def digest(raw):
    return sha256(raw).hexdigest()


@dataclass(frozen=True)
class TokenSpan:
    role: str
    anchor: str
    start: int
    end: int
    token_first: int
    token_end: int
    token_ids: tuple[int,...]
    trim_left: int
    trim_right: int
    literal_sha: str
    multi_token: bool
    split_utf8: bool


@dataclass(frozen=True)
class InputBinding:
    status: str
    ids: tuple[int,...]=()
    spans: tuple[TokenSpan,...]=()
    proof: tuple=()
    execution_permitted: bool=False


class BPECodec:
    """Private instance of the *actual* tokenizer source, no shared worker reset."""
    def __init__(self,assets:Path):
        path=Path(__file__).resolve().parents[3]/"ziwago/app/tokenizer.py"
        if digest(path.read_bytes())!=TOKENIZER_SHA:
            raise ValueError("unqualified tokenizer source")
        for name,expected in ASSET_SHA.items():
            if digest((assets/name).read_bytes())!=expected:raise ValueError("wrong BPE asset")
        spec=importlib.util.spec_from_file_location("orange_bpe_exact",path)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        mod._init_bpe_worker(str(assets/"vocab.json"),str(assets/"merges.txt"))
        self._mod=mod
        self._vocab,self._merges,self._cache=mod._worker_bpe_state()
        self._inverse={v:k for k,v in self._vocab.items()}
        if len(self._inverse)!=50257:raise ValueError("wrong vocabulary inventory")

    def tokens(self,raw):
        if type(raw)is not bytes or not 0<len(raw)<=65536:raise ValueError("invalid input bytes")
        text=raw.decode("utf8","strict")
        if text.strip()!=text:raise ValueError("noncanonical source whitespace")
        ids=tuple(t for p in self._mod._GPT2_PAT.findall(" "+text)
                  for t in self._mod._bpe_encode_piece(p,self._vocab,self._merges,self._cache))
        pieces=tuple(bytes(self._mod._GPT2_BYTE_DECODER[c]for c in self._inverse[t])for t in ids)
        if b"".join(pieces)!=b" "+raw:raise ValueError("native BPE byte reconstruction failed")
        return ids,pieces

    def receipt(self,raw,spans):
        ids,pieces=self.tokens(raw);intervals=[];i=0
        for ix,p in enumerate(pieces):intervals.append((i,i+len(p),ix,p));i+=len(p)
        out=[];used=set()
        for row in sorted(spans,key=lambda v:v["start"]):
            a,b=row["start"]+1,row["end"]+1
            if (not 1<=a<b<=len(raw)+1 or raw[a-1:b-1]!=row["literal"].encode("utf8")):
                raise ValueError("source literal span mismatch")
            hits=[t for t in intervals if t[0]<b and t[1]>a]
            if not hits:raise ValueError("empty BPE span")
            token_set={t[2] for t in hits}
            if used & token_set:raise ValueError("shared BPE across semantic axes")
            used.update(token_set)
            joined=b"".join(t[3]for t in hits);left=a-hits[0][0];right=hits[-1][1]-b
            stop=len(joined)-right
            if joined[left:stop]!=raw[a-1:b-1] or any(ch not in b" \t\r\n" for ch in joined[:left]+joined[stop:]):
                raise ValueError("BPE boundary includes non-span literal bytes")
            def split(p):
                try:p.decode("utf8");return False
                except UnicodeError:return True
            out.append(TokenSpan(row["role"],row["anchor"],a-1,b-1,hits[0][2],hits[-1][2]+1,
                                 ids[hits[0][2]:hits[-1][2]+1],left,right,digest(raw[a-1:b-1]),
                                 len(hits)>1,any(split(t[3])for t in hits)))
        return ids,tuple(out)


class BPEInputAuthority:
    """Current bounded source-role chart, recompiled upon source revocation.

    Only previously supplied Ground/Observed records are installed, with
    immutable SID and no revival. Explicit cue revocation is overlay of the
    raw registration contract, not authority to mint/query an output.
    Whole fact authority always remains with KnowledgeCore.
    """
    axes=("giver","receiver","context")
    def __init__(self,codec:BPECodec,ground,observed):
        if type(codec)is not BPECodec:raise ValueError("exact BPE codec")
        self.codec=codec;self._records={};self._revoked=set();self._cue_revoked=set()
        self._epoch=0
        for r in tuple(ground)+tuple(observed):
            if type(r)not in (Ground,Observed) or r.sid in self._records:raise ValueError("duplicate or invalid grounding source")
            self._records[r.sid]=r
        if not 0<len(self._records)<=2048:raise ValueError("input evidence capacity")
        self._rebuild()

    @property
    def epoch(self):return self._epoch

    def _rebuild(self):
        current=tuple(r for s,r in self._records.items()if s not in self._revoked)
        self._compiler=Compiler(tuple(r for r in current if type(r)is Ground),
                                tuple(r for r in current if type(r)is Observed))

    def append(self,record):
        """New independently declared observation; never revive a SID."""
        if (type(record)not in (Ground,Observed) or record.sid in self._records
                or len(self._records)>=2048):
            raise ValueError("grounding source replay or capacity")
        self._records[record.sid]=record
        try:self._rebuild()
        except BaseException:
            del self._records[record.sid];raise
        self._epoch+=1

    def revoke(self,sid):
        if sid not in self._records:raise ValueError("unknown grounding source")
        if sid not in self._revoked:
            self._revoked.add(sid)
            try:self._rebuild()
            except BaseException:
                self._revoked.remove(sid);raise
            self._epoch+=1

    def revoke_cue(self,scope,query_id,event):
        if not all(type(v)is str and 0<len(v)<=256 for v in (scope,query_id,event)):
            raise ValueError("invalid cue expiry")
        key=(scope,query_id,event)
        if key not in self._cue_revoked:
            if len(self._cue_revoked)>=65536:raise ValueError("cue revocation capacity")
            self._cue_revoked.add(key);self._epoch+=1

    def bind(self,req):
        # No cue or row is issued here. Only verify the existing stated input
        # roles against independently witnessed chart and alias observations.
        try:
            candidate=self._compiler.compile(req.raw)
            if candidate["status"]!="candidate":
                return InputBinding("chart_"+candidate["status"])
            if candidate["authority"] or candidate["raw_sha256"]!=req.query_id or candidate["requested_role"]!=req.focus:
                return InputBinding("chart_role_or_source_mismatch")
            by_role={r["role"]:r for r in candidate["spans"]}
            actual={s.cue.role:s for s in req.spans}
            if set(actual)!=set(self.axes) or len(req.spans)!=len(self.axes):
                return InputBinding("chart_axis_mismatch")
            proof=[]
            for role in self.axes:
                expected=by_role["fact_context" if role=="context" else role];s=actual[role];c=s.cue
                if (c.identity,c.query_id,s.start,s.end)!=(expected["anchor"],req.query_id,expected["start"],expected["end"]):
                    return InputBinding("chart_axis_mismatch")
                if not c.grounded:return InputBinding("chart_ungrounded_cue")
                for event,group in c.witnesses:
                    if (req.scope,c.query_id,event)in self._cue_revoked:return InputBinding("chart_revoked_cue")
                    proof.append(("cue",req.scope,c.query_id,role,c.identity,event,group))
            for sid,refs in candidate["evidence"]:
                if sid in self._revoked or sid not in self._records:return InputBinding("chart_revoked_evidence")
                proof.append(("chart",sid,*refs))
            ids,spans=self.codec.receipt(req.raw,candidate["spans"])
            if len(spans)!=5:return InputBinding("chart_missing_span")
            # Tie exact token bytes and offsets to the receipt without adding
            # any answer IDs; native_ids is supplied only from this binding.
            token_pin=digest(json.dumps(ids,separators=(",",":")).encode())
            proof.append(("bpe",req.query_id,token_pin))
            return InputBinding("bound",ids,spans,tuple(sorted(proof)))
        except (ValueError,TypeError,KeyError,AttributeError,UnicodeError):
            return InputBinding("chart_invalid_input")
