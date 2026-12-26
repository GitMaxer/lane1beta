"""Offline RF-NL numerical infeasibility witnesses for frozen SLL margins.

For each declared target/foil pair, A_i(Delta) = x_i @ (Delta_y-Delta_z).
For nonnegative lambda summing to one, G = A.T lambda, with frozen columns
zeroed. Every feasible final update must satisfy lambda @ deficit <= h(G),
where h is an upper bound on the support of the declared update set.

No native state, training, tokenization, or full feature-by-vocabulary
Jacobian is needed. A positive numerical gap rules out only this particular
set of frozen-feature margin constraints and budgets. Failure to find a
witness is inconclusive, NOT evidence of reachability or native generation.
"""
from __future__ import annotations

import math
import numpy as np


def _limit(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f'Invalid {name}')
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'Invalid {name}')
    return value


def _indices(value, size, name):
    a = np.asarray(value)
    if a.ndim != 1 or a.dtype.kind not in 'iu' or np.any(a >= size) or np.any(a < 0):
        raise ValueError(f'Invalid {name} indices')
    return a.astype(np.intp, copy=False)


def _simplex(value):
    ordered = np.sort(value)[::-1]
    offsets = (np.cumsum(ordered) - 1) / np.arange(1, len(value) + 1)
    k = np.flatnonzero(ordered > offsets)[-1]
    weight = np.maximum(value - offsets[k], 0)
    return weight / weight.sum()


class _Problem:
    def __init__(self, features, projector, position, target, foil, required_margin,
                 radius, mutable_columns, column_norm_cap, protected_basis,
                 protected_radius):
        f, w = np.asarray(features), np.asarray(projector)
        if (f.ndim != 2 or w.ndim != 2 or f.shape[1] != w.shape[0]
                or not f.shape[0] or not f.shape[1] or w.shape[1] < 2
                or f.dtype.kind != 'f' or w.dtype.kind != 'f'):
            raise ValueError('Expected floating features [N,D] and projector [D,V]')
        p = _indices(position, len(f), 'position')
        y = _indices(target, w.shape[1], 'target')
        z = _indices(foil, w.shape[1], 'foil')
        if not 1 <= len(p) <= 1024 or y.shape != p.shape or z.shape != p.shape or np.any(y == z):
            raise ValueError('Require 1..1024 explicit distinct-column margin constraints')
        r = np.asarray(required_margin, dtype=np.float64)
        if r.ndim == 0:
            r = np.full(len(p), r)
        if r.shape != p.shape or not np.isfinite(r).all():
            raise ValueError('Required margin must be finite scalar or one value per constraint')
        cols, inv = np.unique(np.concatenate([y, z]), return_inverse=True)
        self.y, self.z = np.split(inv, 2)
        self.x = np.asarray(f[p], dtype=np.float64)
        # Only selected columns cross the dtype boundary, never the whole W.
        self.w = np.asarray(w[:, cols].T, dtype=np.float64)
        if not np.isfinite(self.x).all() or not np.isfinite(self.w).all():
            raise ValueError('Selected features and columns must be finite')
        if mutable_columns is None:
            self.mutable = np.ones(len(cols), dtype=bool)
        else:
            m = np.asarray(mutable_columns)
            if m.dtype != np.bool_ or m.shape != (w.shape[1],):
                raise ValueError('Mutable columns must be an explicit vocabulary-length bool mask')
            self.mutable = m[cols]
        self.radius = _limit(radius, 'update radius')
        self.cap = None if column_norm_cap is None else _limit(column_norm_cap, 'column norm cap')
        if protected_basis is None:
            if protected_radius is not None:
                raise ValueError('Protected radius requires an explicit orthonormal basis')
            self.q = None
            self.epsilon = None
        else:
            q = np.asarray(protected_basis, dtype=np.float64)
            if (q.ndim != 2 or q.shape[0] != f.shape[1] or not 1 <= q.shape[1] <= q.shape[0]
                    or not np.isfinite(q).all()
                    or not np.allclose(q.T @ q, np.eye(q.shape[1]), rtol=0, atol=1e-10)):
                raise ValueError('Protected basis must have orthonormal columns')
            self.q = q
            self.epsilon = _limit(protected_radius, 'protected radius')
        self.cols, self.required = cols, r
        self.baseline = np.einsum('ij,ij->i', self.x, self.w[self.y] - self.w[self.z])
        self.deficit = r - self.baseline
        if not np.isfinite(self.deficit).all():
            raise ValueError('Nonfinite margin calculation')

    def aggregate(self, lam):
        g = np.zeros_like(self.w)
        weighted = lam[:, None] * self.x
        np.add.at(g, self.y, weighted)
        np.add.at(g, self.z, -weighted)
        g[~self.mutable] = 0
        return g

    def action(self, v):
        return np.einsum('ij,ij->i', self.x, v[self.y] - v[self.z])

    @staticmethod
    def direction(g):
        norm = np.linalg.norm(g)
        return norm, g / norm if norm else np.zeros_like(g)

    def evaluate(self, lam, *, gradient=False):
        g = self.aggregate(lam)
        # All supports are upper bounds for the same final-delta constraint.
        n, u = self.direction(g)
        supports = {'frobenius': self.radius * n}
        directions = {'frobenius': self.radius * u}
        if self.cap is not None:
            norms = np.linalg.norm(g, axis=1)
            unit = np.divide(g, norms[:, None], out=np.zeros_like(g), where=norms[:, None] > 0)
            supports['column_cap'] = self.cap * norms.sum() - np.einsum('ij,ij->', g, self.w)
            v = self.cap * unit - self.w
            v[~self.mutable] = 0
            directions['column_cap'] = v
        if self.q is not None:
            # Identity G = G_perp + G_parallel holds even with floating QR.
            # Cauchy-Schwarz uses ||G_perp|| and ||GQ|| directly, so the bound
            # remains valid for the exact declared ||Q.T @ Delta|| constraint.
            coeff = g @ self.q
            parallel = coeff @ self.q.T
            pn, pu = self.direction(g - parallel)
            cn, cu = self.direction(coeff)
            supports['protected'] = self.radius * pn + self.epsilon * cn
            directions['protected'] = self.radius * (pu - (pu @ self.q) @ self.q.T) + self.epsilon * (cu @ self.q.T)
        bound_name = min(supports, key=supports.get)
        required_delta = float(lam @ self.deficit)
        gap = required_delta - float(supports[bound_name])
        if not math.isfinite(gap) or not all(math.isfinite(v) for v in supports.values()):
            raise ValueError('Nonfinite certificate arithmetic')
        if gradient:
            return gap, self.deficit - self.action(directions[bound_name])
        # The witness is numerical, not interval arithmetic. Use a scale that
        # does not disappear if large individual terms cancel in G or margins.
        xnorm = np.linalg.norm(self.x, axis=1)
        base_scale = xnorm * (np.linalg.norm(self.w[self.y], axis=1) + np.linalg.norm(self.w[self.z], axis=1))
        scale = max(1., float(lam @ (np.abs(self.required) + base_scale + 2*self.radius*xnorm)),
                    *(abs(float(v)) for v in supports.values()))
        if self.cap is not None:
            scale = max(scale, float(lam @ (base_scale + 2*self.cap*xnorm)))
        if self.q is not None:
            scale = max(scale, float(lam @ ((2*self.radius + 2*self.epsilon)*xnorm)))
        if not math.isfinite(scale):
            raise ValueError('Nonfinite certificate scale')
        return {'lambda': lam.tolist(), 'weighted_baseline_margin': float(lam @ self.baseline),
                'weighted_required_margin': float(lam @ self.required),
                'required_weighted_delta': required_delta,
                'support_upper_bounds': {k: float(v) for k,v in supports.items()},
                'active_bound': bound_name, 'raw_gap': gap, 'arithmetic_scale': scale}


def margin_infeasibility_witness(features, projector, position, target, foil,
        required_margin, *, radius, mutable_columns=None, column_norm_cap=None,
        protected_basis=None, protected_radius=None, iterations=64,
        atol=1e-9, rtol=1e-8, witness=None):
    """Search nonnegative joint margin witnesses, or recheck a supplied witness.

    radius bounds the Frobenius norm of the **final** weight delta, after any
    native retraction/normalization. A cap, if given, bounds each mutable final
    column norm. With Q supplied, protected_radius bounds ||Q.T @ Delta||_F, for Delta shaped [D,V]. Frozen
    columns may not change at all. No claim is made for omitted foils, other
    acceptable answers, uncaptured features or nonlinear dynamics.

    Inputs are arrays; position/target/foil are explicit integer arrays of
    matching length, target and foil are vocabulary column indices (not IDs).
    Returned coefficients are independently recheckable using witness=...
    Search is heuristic; only the evaluated nonnegative witness is evidence.
    """
    if type(iterations) is not int or not 0 <= iterations <= 256:
        raise ValueError('iterations must be in 0..256')
    atol, rtol = _limit(atol, 'atol'), _limit(rtol, 'rtol')
    if atol < 1e-12 or rtol < 1e-12:
        raise ValueError('Numerical tolerance cannot be below 1e-12')
    problem = _Problem(features, projector, position, target, foil, required_margin,
                       radius, mutable_columns, column_norm_cap, protected_basis, protected_radius)
    m = len(problem.required)
    if witness is not None:
        lam = np.asarray(witness, dtype=np.float64)
        if (lam.shape != (m,) or not np.isfinite(lam).all() or np.any(lam < 0)
                or not np.isclose(lam.sum(), 1, atol=1e-12, rtol=0)):
            raise ValueError('Witness must be nonnegative and sum to one')
        best = problem.evaluate(lam / lam.sum())
    else:
        uniform = np.full(m, 1/m)
        # Score all singleton witnesses together in O(MD) work (plus optional
        # protected projection). Use the best as an additional start.
        # Vectorize singleton supports to avoid M full compact aggregations.
        x, y, z = problem.x, problem.y, problem.z
        yn, zn = problem.mutable[y], problem.mutable[z]
        count = yn.astype(float) + zn
        norms = np.linalg.norm(x, axis=1)
        singleton = problem.radius * norms * np.sqrt(count)
        if problem.cap is not None:
            base = yn*np.einsum('ij,ij->i', x, problem.w[y]) - zn*np.einsum('ij,ij->i', x, problem.w[z])
            singleton = np.minimum(singleton, problem.cap*norms*count-base)
        if problem.q is not None:
            c = x @ problem.q
            singleton = np.minimum(singleton, np.sqrt(count)*(problem.radius*np.linalg.norm(x-c@problem.q.T,axis=1)+problem.epsilon*np.linalg.norm(c,axis=1)))
        one = np.zeros(m); one[int(np.argmax(problem.deficit-singleton))] = 1.
        best = max((problem.evaluate(uniform), problem.evaluate(one)), key=lambda a:a['raw_gap'])
        for start in (uniform, one):
            lam = start.copy()
            for k in range(iterations):
                _, grad = problem.evaluate(lam, gradient=True)
                if not np.isfinite(grad).all():
                    raise ValueError('Nonfinite witness search gradient')
                grad -= grad.mean()
                denom = np.max(np.abs(grad))
                if not denom:
                    break
                lam = _simplex(lam + grad / (denom * math.sqrt(k+1)))
                candidate = problem.evaluate(lam)
                if candidate['raw_gap'] > best['raw_gap']:
                    best = candidate
    tolerance = atol + rtol*best['arithmetic_scale']
    # Never label a floating near-zero gap as an infeasibility witness.
    if not math.isfinite(tolerance):
        raise ValueError('Invalid numerical tolerance')
    found = bool(best['raw_gap'] > tolerance)
    return {'status': 'NUMERICAL_INFEASIBILITY_WITNESS' if found else 'INCONCLUSIVE',
            'constraints': m, 'unique_selected_columns': len(problem.cols),
            'mutable_selected_columns': int(problem.mutable.sum()),
            'final_delta_frobenius_radius': problem.radius, 'final_column_norm_cap': problem.cap,
            'protected_basis_rank': 0 if problem.q is None else problem.q.shape[1],
            'protected_frobenius_radius': problem.epsilon,
            'numerical_tolerance': tolerance, 'witness': best,
            'frozen_feature_constraints_only': True, 'full_vocabulary_margin_claimed': False,
            'reachability_proven': False, 'native_ticks': 0, 'release_permitted': False}


def diagnose_native_capture(core, batch, capture_receipt, requests, *, anchor_path,
        anchor_receipt, radius, mutable_columns=None, column_norm_cap=None,
        protected_basis=None, protected_radius=None, iterations=64):
    """Bridge a verified FrozenReplayBatch to the offline joint-margin probe.

    requests: explicit (position_id, foil_token_id, required_margin) triples.
    The desired target is the captured canonical token, not a claim that all
    alternative acceptable continuations are impossible. Only eventful rows
    are scored; missing events are reported, not silently substituted.
    """
    return _native_capture_probe(core,batch,capture_receipt,requests,anchor_path=anchor_path,
        anchor_receipt=anchor_receipt,radius=radius,mutable_columns=mutable_columns,
        protected_basis=protected_basis,protected_radius=protected_radius,
        solver=margin_infeasibility_witness,solver_options={'column_norm_cap':column_norm_cap,'iterations':iterations},
        result_key='certificate',preserve_dtype=False)


def _native_capture_probe(core,batch,capture_receipt,requests,*,anchor_path,anchor_receipt,
        radius,mutable_columns,protected_basis,protected_radius,solver,solver_options,
        result_key,preserve_dtype,full_vocabulary=False):
    """Shared internal exact-anchor bridge; callbacks are local probe implementations."""
    import hashlib
    import inspect
    from pathlib import Path
    import torch
    from ziwago.cortex.trace_frozen_replay import _payload, _prepare
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.organism.trace_anchor import preflight_trace_anchor, _assert_current

    requests = tuple(requests)
    if full_vocabulary:
        if (not 1<=len(requests)<=1024 or any(not isinstance(r,tuple) or len(r)!=2
                or not isinstance(r[0],str) or not isinstance(r[1],(int,float))
                or isinstance(r[1],bool) or not math.isfinite(r[1]) or r[1]<=0 for r in requests)
                or len({r[0] for r in requests})!=len(requests)):
            raise ValueError('Require unique explicit native position/positive-margin pairs')
    elif (not 1 <= len(requests) <= 1024 or any(not isinstance(r, tuple) or len(r) != 3
            or not isinstance(r[0], str) or type(r[1]) is not int
            or not isinstance(r[2], (int,float)) or isinstance(r[2],bool) or not math.isfinite(r[2])
            for r in requests) or len({(r[0],r[1]) for r in requests}) != len(requests)):
        raise ValueError('Require unique explicit native position/foil/margin triples')
    if (capture_receipt.get('status') != 'CAPTURED_NOT_ACCEPTED'
            or capture_receipt.get('source_restored') is not True
            or capture_receipt.get('anchor') != anchor_receipt.get('anchor')
            or capture_receipt.get('batch_sha256') != data_sha256(_payload(batch))):
        raise ValueError('Native capture identity mismatch')
    proof = preflight_trace_anchor(core, anchor_path, anchor_receipt)
    if proof.get('status') != 'EXACT_ANCHOR_VERIFIED' or proof.get('anchor') != capture_receipt['anchor']:
        raise ValueError('Exact native capture anchor required')
    try:
        loop = core.spiking_language_loop
        device = loop.w_projector.device
        ids = list(loop.token_ids)
        if len(ids) != len(set(ids)) or loop.token_to_col != {t:i for i,t in enumerate(ids)}:
            raise ValueError('Invalid native column order')
        lookup = {p:i for i,p in enumerate(batch.case_ids)}
        full_mask = None
        if mutable_columns is not None:
            full_mask = np.asarray(mutable_columns)
            if full_mask.dtype!=np.bool_ or full_mask.shape!=(len(ids),):
                raise ValueError('Require native vocabulary-length mutable mask')
        q = None if protected_basis is None else np.asarray(protected_basis,dtype=np.float64)
        def array_receipt(value):
            if value is None:
                return None
            return {'shape':list(value.shape),'dtype':str(value.dtype),
                    'sha256':hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
        with torch.no_grad():
            read, targets, eventful, _, _ = _prepare(batch, loop, device)
            targets = targets.cpu().tolist(); eventful = eventful.cpu().tolist()
            selected, missing = [], []
            for req in requests:
                pid,foil,threshold=(req[0],None,req[1]) if full_vocabulary else req
                if pid not in lookup or (not full_vocabulary and foil not in loop.token_to_col):
                    raise ValueError('Unknown native position or foil token')
                row = lookup[pid]; target = targets[row]
                other=None if full_vocabulary else loop.token_to_col[foil]
                if target == other:
                    raise ValueError('Canonical target cannot be its own foil')
                rec = {'position_id':pid,'target_token_id':ids[target],
                       'foil_token_id':foil,'required_margin':float(threshold)}
                if not eventful[row]:
                    missing.append(rec)
                else:
                    selected.append((row,target,other,rec))
            report = {'status':'NO_EVENTFUL_CONSTRAINTS','requested_constraints':len(requests),
                      'eventless_constraints':missing,'scored_constraints':len(selected),
                      'constraint_coverage_complete':not missing,
                      'constraint_order':[r[3] for r in selected],
                      'native_anchor':proof['anchor'],'batch_sha256':capture_receipt['batch_sha256'],
                      'request_sha256':data_sha256(requests),
                      'diagnostic_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      'solver_source_sha256':hashlib.sha256(Path(inspect.getfile(solver)).read_bytes()).hexdigest(),
                      'canonical_target_only':True,'native_ticks':0,'release_permitted':False,
                      'mutable_mask_receipt':array_receipt(full_mask),
                      'protected_basis_receipt':array_receipt(q),
                      result_key:None}
            if full_vocabulary:
                report['registered_vocabulary_size']=len(ids)
                report['complete_tokenizer_vocabulary']=set(ids)==set(core._id_to_token_raw)
                report['registered_token_ids_sha256']=data_sha256(ids)
            if selected:
                rows,y,z,rec=zip(*selected)
                xx=read.index_select(0,torch.tensor(rows,device=device)).double().cpu().numpy()
                if full_vocabulary:
                    from tools.probes.sll_active_vocabulary import ColumnSource
                    source=ColumnSource(loop.w_projector)
                    result=solver(xx,source,y,[r['required_margin'] for r in rec],radius=radius,
                        mutable_columns=full_mask,protected_basis=q,protected_radius=protected_radius,**solver_options)
                    # Full registered projector is streamed by the solver, not
                    # cloned wholesale or confused with the tokenizer vocabulary.
                    report['active_constraint_tokens']=[{'position_id':rec[i]['position_id'],
                        'target_token_id':rec[i]['target_token_id'],'foil_token_id':ids[j]}
                        for i,j in result.get('active_pairs',[])]
                else:
                    cols=np.unique(np.array([*y,*z],dtype=np.int64))
                    local={c:i for i,c in enumerate(cols.tolist())}
                    mask=None if full_mask is None else full_mask[cols]
                    # Only selected rows and columns moved to CPU.
                    ww=loop.w_projector.index_select(1,torch.as_tensor(cols,device=device))
                    if preserve_dtype and ww.dtype not in (torch.float32,torch.float64):
                        raise ValueError('Native intervention bridge requires float32 or float64 projector')
                    ww=(ww if preserve_dtype else ww.double()).cpu().numpy()
                    result=solver(xx,ww,np.arange(len(rows)),
                        [local[c] for c in y],[local[c] for c in z],
                        [r['required_margin'] for r in rec],radius=radius,mutable_columns=mask,
                        protected_basis=q,protected_radius=protected_radius,**solver_options)
                    report['selected_native_column_indices']=cols.tolist()
                    report['selected_native_token_ids']=[ids[c] for c in cols]
                if preserve_dtype and result.get('candidate') is not None:
                    if missing:
                        # Never hand out a constructive patch as a solution to
                        # requests whose native features were not all observed.
                        result['candidate']=None
                        result['candidate_suppressed_due_to_missing_events']=True
                        result['status']='INCOMPLETE_EVENTFUL_COVERAGE'
                    else:
                        candidate=result['candidate']
                        candidate['native_column_indices']=(candidate['column_indices'] if full_vocabulary else
                            [int(cols[c]) for c in candidate['column_indices']])
                        candidate['native_token_ids']=[ids[c] for c in candidate['native_column_indices']]
                if preserve_dtype and missing and result['status']=='ALREADY_SATISFIED':
                    result['status']='INCOMPLETE_EVENTFUL_COVERAGE'
                if full_vocabulary and missing:
                    result['full_registered_vocabulary_verified']=False
                report['status']=result['status'];report[result_key]=result
    finally:
        _assert_current(core, anchor_receipt)
    report['source_restored']=True
    return report
