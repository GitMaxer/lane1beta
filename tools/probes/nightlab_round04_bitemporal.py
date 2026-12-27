"""Offline bitemporal admission/reference for external knowledge receipts.

No import into Ziwago runtime, no learned weights or real world fact claims.
World/source time and organism acquisition ticks are separate axes. A
closed historical validity interval and an erroneous retracted assertion
are not interchangeable operations. Ambiguity is explicit.
"""
from __future__ import annotations
import hashlib
import json
from copy import deepcopy


def _int(value,name,*,nonnegative=False):
    if type(value) is not int or (nonnegative and value<0):
        raise ValueError(f'{name} must be an exact integer'+(' >=0' if nonnegative else ''))
    return value


def _text(value,name):
    if not isinstance(value,str) or not value.strip():raise ValueError(f'{name} must be nonempty text')
    return value


def _sha(value,name):
    if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError(f'{name} must be a lowercase SHA256 digest')
    return value


def _canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def source_id(text):
    """Only a fixture helper. In real ingestion hash authorized source bytes."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def assert_fact(subject,predicate,value,*,valid_from,valid_until=None,source_vintage,acquired_tick,source_sha256):
    return dict(kind='assert',subject=subject,predicate=predicate,value=value,valid_from=valid_from,
                valid_until=valid_until,source_vintage=source_vintage,acquired_tick=acquired_tick,source_sha256=source_sha256)


def close_fact(target_id,*,valid_until,source_vintage,acquired_tick,source_sha256):
    return dict(kind='close',target_id=target_id,valid_until=valid_until,source_vintage=source_vintage,
                acquired_tick=acquired_tick,source_sha256=source_sha256)


def retract_fact(target_id,*,source_vintage,acquired_tick,source_sha256):
    return dict(kind='retract',target_id=target_id,source_vintage=source_vintage,acquired_tick=acquired_tick,source_sha256=source_sha256)


class FactLedger:
    """Immutable receipt records, append-only logical corrections, small CPU oracle.

    This is not a truth verifier: assertions/source hashes are caller-attested.
    World time uses a single caller-pinned integer scale, source vintage uses
    that same chosen scale; acquisition uses independent native ticks. An
    as-of tick sees the complete batch of receipts acquired at that tick.
    """
    def __init__(self):self._records=[]

    def export(self):return deepcopy(self._records)
    def content_sha256(self):return hashlib.sha256(_canonical(self._records)).hexdigest()

    @staticmethod
    def _visible(records,as_of_tick):
        assertions={};effective_ends={};retractions=set();changes={}
        for r in records:
            if r['acquired_tick']>as_of_tick:break
            if r['kind']=='assert':
                assertions[r['id']]=r;effective_ends[r['id']]=r['valid_until'];changes[r['id']]=[]
            elif r['kind']=='close':
                effective_ends[r['target_id']]=r['valid_until'];changes[r['target_id']].append(r['id'])
            else:
                retractions.add(r['target_id']);changes[r['target_id']].append(r['id'])
        return assertions,effective_ends,retractions,changes

    @classmethod
    def _prepare(cls,record,prior):
        if not isinstance(record,dict):raise ValueError('receipt must be a mapping')
        common={'kind','source_vintage','acquired_tick','source_sha256'}
        kind=record.get('kind')
        allowed={'assert':common|{'subject','predicate','value','valid_from','valid_until'},
                 'close':common|{'target_id','valid_until'},'retract':common|{'target_id'}}
        if not isinstance(kind,str) or kind not in allowed or set(record)!=allowed[kind]:raise ValueError('receipt schema mismatch')
        tick=_int(record['acquired_tick'],'acquired_tick',nonnegative=True)
        _int(record['source_vintage'],'source_vintage');_sha(record['source_sha256'],'source_sha256')
        if prior and tick<prior[-1]['acquired_tick']:raise ValueError('acquisition receipt cannot go backwards')
        if kind=='assert':
            for k in ('subject','predicate','value'):_text(record[k],k)
            start=_int(record['valid_from'],'valid_from');end=record['valid_until']
            if end is not None and _int(end,'valid_until')<=start:raise ValueError('nonempty half-open validity required')
        else:
            target=_sha(record['target_id'],'target_id')
            a,ends,retracted,_=cls._visible(prior,tick)
            if target not in a or target in retracted:raise ValueError('correction requires an existing unretracted assertion')
            if kind=='close':
                end=_int(record['valid_until'],'valid_until');old=ends[target]
                if end<=a[target]['valid_from'] or (old is not None and end>=old):
                    raise ValueError('closure must shorten a nonempty existing interval')
        receipt_id=hashlib.sha256(_canonical(record)).hexdigest()
        if any(r['id']==receipt_id for r in prior):raise ValueError('duplicate evidence receipt')
        return {**record,'id':receipt_id}

    def append_batch(self,records):
        """Validate complete batch before committing; no partial schema/identity writes."""
        if not isinstance(records,(tuple,list)) or not records:raise ValueError('nonempty receipt batch required')
        candidate=self.export();ids=[]
        for record in records:
            r=self._prepare(record,candidate);candidate.append(r);ids.append(r['id'])
        self._records=candidate
        return ids

    def append(self,record):return self.append_batch([record])[0]

    def query(self,subject,predicate,*,valid_at,as_of_tick):
        _text(subject,'subject');_text(predicate,'predicate');at=_int(valid_at,'valid_at');tick=_int(as_of_tick,'as_of_tick',nonnegative=True)
        assertions,ends,retracted,changes=self._visible(self._records,tick)
        values={}
        for rid,r in assertions.items():
            end=ends[rid]
            if (rid in retracted or (r['subject'],r['predicate'])!=(subject,predicate)
                    or at<r['valid_from'] or (end is not None and at>=end)):continue
            values.setdefault(r['value'],[]).append(dict(assertion_id=rid,source_sha256=r['source_sha256'],source_vintage=r['source_vintage'],acquired_tick=r['acquired_tick'],valid_from=r['valid_from'],valid_until=end,correction_ids=list(changes[rid])))
        alternatives=[dict(value=v,evidence=sorted(rows,key=lambda x:x['assertion_id'])) for v,rows in sorted(values.items())]
        return dict(status='absent' if not alternatives else 'unique' if len(alternatives)==1 else 'ambiguous',alternatives=alternatives,
                    valid_at=at,as_of_tick=tick)


def fixture():
    ledger=FactLedger();subject,predicate='Synthetic lab','status';src=source_id('synthetic receipt A')
    a=ledger.append(assert_fact(subject,predicate,'alpha',valid_from=0,source_vintage=2,acquired_tick=10,source_sha256=src))
    def read(at,tick):return ledger.query(subject,predicate,valid_at=at,as_of_tick=tick)
    controls={'before_acquisition':read(5,9),'before_change_known':read(25,29)}
    ledger.append_batch([close_fact(a,valid_until=20,source_vintage=25,acquired_tick=30,source_sha256=source_id('synthetic interval close')),
                        assert_fact(subject,predicate,'beta',valid_from=20,source_vintage=25,acquired_tick=30,source_sha256=source_id('synthetic receipt B'))])
    controls.update(old_truth_after_change=read(15,30),new_truth_after_change=read(25,30),old_knowledge_view=read(25,29))
    ledger.append(assert_fact(subject,predicate,'gamma',valid_from=20,source_vintage=31,acquired_tick=35,source_sha256=source_id('synthetic conflicting report')))
    controls['unresolved_conflict']=read(25,35)
    # Correction that alpha was erroneous, different from closing real alpha.
    ledger.append_batch([retract_fact(a,source_vintage=36,acquired_tick=40,source_sha256=source_id('synthetic correction')),
                        assert_fact(subject,predicate,'delta',valid_from=0,valid_until=20,source_vintage=36,acquired_tick=40,source_sha256=source_id('synthetic corrected receipt'))])
    controls.update(corrected_history=read(15,40),old_belief_receipt=read(15,30))
    return dict(protocol='offline-bitemporal-v1',ledger_sha256=ledger.content_sha256(),receipts=ledger.export(),controls=controls)

if __name__=='__main__':print(json.dumps(fixture(),ensure_ascii=False,sort_keys=True,indent=2))
