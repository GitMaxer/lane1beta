"""D02 explicit finite observed count dispatch to actual pinned Yellow GY31.
Different output contracts, not a proof of global truth or a HKB writer.
"""
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import hashlib,json
from gy31_pinned import ultimate_core as core
from gy31_pinned.hkb_direct import bind_hkb_read
from gy31_pinned.observed_conjunctive import PatternIntent,PatternVariable,PatternAtom,PatternBudget
from gy31_pinned.observed_factorized import FactorizedIntent,FactorizedBudget,FactorizedResult,read_factorized_patterns

SOURCE_COMMIT="b7e1315460d3fbab580c2c0bac7b44bd8b3cec73"
CORE_COMMIT="a262b357b862b295c8ecb9396e82ceeb407b2b15"
ROOT=Path(__file__).resolve().parent/"gy31_pinned"

def verify_sources():
    records=json.loads((ROOT/"MANIFEST.json").read_text())
    for item in records:
        raw=(ROOT/item["file"]).read_bytes()
        if item["commit"]!=SOURCE_COMMIT or hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=item["sha"]:
            raise ValueError("wrong pinned GY31 source")
    if hashlib.sha256((ROOT/"ultimate_core.py").read_bytes()).hexdigest()!="68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998":raise ValueError("wrong core source")
    return len(records)+1

class CountPurpose(str,Enum):
    COUNT="count";BLOCKS="blocks";SELECTED="selected";ALL="all"
@dataclass(frozen=True)
class CountRequest:
    pattern:PatternIntent
    separator:tuple[str,...]
    purpose:CountPurpose
    selected:tuple[tuple[str,...],...]=()
    def intent(self):
        if not isinstance(self.purpose,CountPurpose):raise ValueError("explicit count purpose required")
        if (self.purpose==CountPurpose.SELECTED)!=bool(self.selected):raise ValueError("selected assignment inventory must match purpose")
        return FactorizedIntent(self.pattern,self.separator,self.purpose in (CountPurpose.BLOCKS,CountPurpose.ALL),
                               self.selected,self.purpose==CountPurpose.ALL)

def dispatch_count(binding,world,request:CountRequest,*,expected_owner:str,work_budget:int,limits:FactorizedBudget,method:str,qualification:str)->FactorizedResult:
    if not isinstance(request,CountRequest) or not isinstance(request.pattern,PatternIntent):raise ValueError("explicit typed count request required")
    if request.pattern.owner!=expected_owner:raise ValueError("wrong request owner")
    verify_sources()  # local artifact integrity; outside Yellow logical-work budget
    # Explicitly separate work cap, count cap, block/choice caps, selected cap,
    # explicit all-pattern cap. No auto fallback or result/status conflation.
    return read_factorized_patterns(binding,world,request.intent(),budget=work_budget,limits=limits,method=method,qualification=qualification)
