"""Compiled dependency DAG for sparse operator execution across selected pages."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .engine import KnowledgeFrame,OperatorBank,ZonePage,Phase,Unitary,Join,ChartPath,Bind,MultiBind,Cost,digest,unitary_step,chart_step,compile_chart,chart_compile_key

@dataclass(frozen=True)
class PreparedRead:
    frame_identity:str
    values:np.ndarray
    selected:tuple[int,...]
    costs:Cost
    evaluated_nodes:tuple[int,...]
    node_digests:tuple[tuple[int,str],...]

class PreparedResonator:
    """Compile geometry and dependency identities, not queries or learned answers.

    Exactly one call-local cache. No reuse across source frames. Precompiles
    phase multipliers; preserves signed sketch backend explicitly. No FFT
    when all programs choose event/dense modes. Full page resonance returned.
    """
    def __init__(self,bank:OperatorBank,template:KnowledgeFrame,pages):
        pages=tuple(pages)
        if not pages:raise ValueError('at least one page')
        d=pages[0].memory.shape[1];names=template.names;ns=len(names)
        keys={};nodes=[];outputs=[];requirements=[]
        for page in pages:
            n,_=bank.compile(template,page.program)
            if page.memory.shape!=(n,d):raise ValueError('page width mismatch')
            names_to_node=dict(zip(names,range(ns)))
            for step in page.program.steps:
                if isinstance(step,Phase):key=('phase',step.operator,None,None,(names_to_node[step.src],))
                elif isinstance(step,Unitary):key=('unitary',step.operator,None,None,(names_to_node[step.src],))
                elif isinstance(step,Join):key=('join',None,None,None,tuple(names_to_node[src] for src in step.sources))
                elif isinstance(step,ChartPath):key=('chart',step.chart,step.mode,(step.path,step.inverse),(names_to_node[step.src],))
                elif isinstance(step,MultiBind):key=('multi',step.operator,step.backend,step.order,tuple(names_to_node[src] for src in step.sources))
                else:key=('sketch',step.operator,step.backend,None,(names_to_node[step.left],names_to_node[step.right]))
                if key not in keys:
                    keys[key]=ns+len(nodes);nodes.append(key)
                names_to_node[step.dst]=keys[key]
            outputs.append(names_to_node[page.program.output])
            req=set()
            def visit(i):
                if i<ns or i in req:return
                req.add(i)
                for j in nodes[i-ns][-1]:visit(j)
            visit(outputs[-1])
            requirements.append(frozenset(req))
        self._bank=bank;self._pages=pages;self._names=names;self._widths=template.widths
        self._nodes=tuple(nodes);self._outputs=tuple(outputs);self._requirements=tuple(requirements);self._d=d
        self._compiled={name:bank.phases[name].compile() for kind,name,_,_,_ in nodes if kind=='phase'}
        self._chart_compiled={chart_compile_key(name,order[0],mode):compile_chart(bank.charts[name],order[0],mode) for kind,name,mode,order,_ in nodes if kind=='chart' and mode in ('fused','variable_fused')}
    @property
    def node_count(self):return len(self._nodes)
    @property
    def compiled_array_bytes(self):
        return sum(x.additional_bytes for x in self._compiled.values())+sum(x.additional_bytes for x in self._chart_compiled.values())
    def quote(self,frame,g,*,trace=True):
        from .work_budget import quote
        return quote(self,frame,g,trace)
    def read(self,frame,g,*,trace=True,budget=None):
        if budget is not None:
            from .work_budget import WorkBudget
            if not isinstance(budget,WorkBudget):raise ValueError('WorkBudget required')
            budget.require(self.quote(frame,g,trace=trace))
        if not isinstance(frame,KnowledgeFrame) or (frame.names,frame.widths)!=(self._names,self._widths):
            raise ValueError('source signature does not match prepared program')
        g=np.asarray(g,dtype=np.float64);pages=self._pages
        if g.shape!=(len(pages),) or not np.isfinite(g).all() or np.any(g<0) or not np.isclose(g.sum(),1,atol=1e-12):
            raise ValueError('nonnegative normalized independent gate required')
        initial=frame.identity;selected=tuple(int(i) for i in np.flatnonzero(g))
        required=sorted(set().union(*(self._requirements[i] for i in selected)))
        ns=len(self._names)
        values=list(frame.fields().values())+[None]*len(self._nodes)
        cost=Cost();receipts=[]
        for i in required:
            kind,name,backend,order,parents=self._nodes[i-ns]
            if kind=='phase':
                op=self._compiled[name];x=op.apply_real(values[parents[0]])
                cost=cost+Cost(phase_channels=op.operator.width)
            elif kind=='join':
                x=np.concatenate([values[j]for j in parents]);cost=cost+Cost(join_terms=len(x))
            elif kind=='chart':
                path,inverse=order;chart=self._bank.charts[name]
                x,ccost=chart_step(chart,values[parents[0]],path,inverse,backend,self._chart_compiled.get(chart_compile_key(name,path,backend)))
                cost=cost+ccost
            elif kind=='unitary':
                x,ucost=unitary_step(self._bank.unitaries[name],values[parents[0]])
                cost=cost+ucost
            elif kind=='multi':
                op=self._bank.multi[name];r=op.receipt(tuple(values[j] for j in parents),backend,order)
                x=r.value
                cost=cost+Cost(hash_terms=sum(r.input_nnz),products=sum(v or 0 for v in r.stage_products),
                               fft_bins=sum(m=='fft' for m in r.modes)*(op.width//2+1),
                               fold_additions=sum(m=='dense' for m in r.modes)*(op.width-1),
                               source_sign_terms=sum(len(values[j]) for j in parents) if backend=='outer' else sum(r.input_nnz),
                               pair_address_terms=sum((p or 0) for p,m in zip(r.stage_products,r.modes) if m in ('event','outer')))
            elif backend=='direct' and not trace:
                op=self._bank.sketches[name];a,bb=(values[j] for j in parents)
                nx,ny=int(np.count_nonzero(a)),int(np.count_nonzero(bb))
                x=op.bind_fast(a,bb,'direct')
                cost=cost+Cost(hash_terms=nx+ny,products=nx*ny,source_sign_terms=nx+ny,pair_address_terms=nx*ny,support_scan_terms=len(a)+len(bb))
            else:
                r=self._bank.sketches[name].receipt(values[parents[0]],values[parents[1]],backend)
                x=r.value
                cost=cost+Cost(hash_terms=r.hash_terms,products=r.products or 0,fft_bins=r.fft_bins,fold_additions=r.fold_additions,source_sign_terms=r.source_sign_terms,pair_address_terms=r.pair_address_terms,diagnostic_count_terms=r.diagnostic_count_terms)
            values[i]=x
            if trace:receipts.append((i,digest(x)))
        y=np.zeros((len(pages),self._d))
        for i in selected:
            w=pages[i].memory
            y[i]=(pages[i].feature(values[self._outputs[i]])@w)*g[i]
            cost=cost+pages[i].preprocessing_cost+Cost(memory_macs=w.size,weight_muls=self._d)
        if initial!=frame.identity or not np.isfinite(y).all():raise RuntimeError('invalid prepared resonance')
        y=np.frombuffer(y.tobytes(),dtype=y.dtype).reshape(y.shape)
        return PreparedRead(initial,y,selected,cost,tuple(required),tuple(receipts))
