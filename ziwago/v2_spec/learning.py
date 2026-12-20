"""Ten-state stack automaton with strictly per-transition local learning."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import math

import numpy as np

from .config import ACTIONS, ASSETS, CONTENT_ROLES, HARD, INPUTS, NONE, OTHER, ROLES
from .state import BOUNDARY_WORDS, EOS_TOKEN, PUSH_ROLES, State, input_class, onehot


class GoldActions(list):
    """List-compatible train targets, with explicit parse/representability diagnostics.

    A POP is placed on the first token AFTER a dependency subtree's right edge:
    stack actions precede consumption, so its final filler stays in the child.
    Simultaneous closures and closures at EOS cannot be represented by one action.
    They are reported, never repaired by adding tokens or consulting future input
    at inference. ``depths`` contains the pre-token target depths, including EOS.
    """

    def __init__(self, actions, depths, contexts, report):
        super().__init__(actions)
        self.depths = depths
        self.contexts = contexts
        self.report = report


def gold_actions(document, d_max=4):
    """Derive labels from one-based UD heads. This function is TRAIN-ONLY."""
    document = tuple(document)
    size = len(document)
    actions = ["SWAP"] * size + ["STAY"]
    depths = [0] * (size + 1)
    counts = Counter()
    issues = []
    children = defaultdict(list)
    parents = {}

    def issue(kind, position, **details):
        counts[kind] += 1
        issues.append({"kind": kind, "position": int(position), **details})

    for i, token in enumerate(document):
        if not isinstance(token.head, (int, np.integer)) or not 0 <= token.head <= size or token.head == i + 1:
            issue("invalid_head", i, head=int(token.head) if isinstance(token.head, (int, np.integer)) else str(token.head))
            continue
        if token.head:
            parents[i] = token.head - 1
            children[token.head - 1].append(i)

    def descendants(root):
        found, work = set(), [root]
        while work:
            node = work.pop()
            if node in found:
                issue("dependency_cycle", node)
                continue
            found.add(node)
            work.extend(children[node])
        return found

    clause_relations = {"acl", "advcl", "ccomp", "xcomp", "csubj"}
    # A lexical marker is only a clause opener if UD attaches it to the clause
    # head, or it is a relative determiner directly above a clause argument.
    # Otherwise e.g. ``that region`` inside an acl subtree becomes a fake PUSH.
    clause_argument_relations = {"nsubj", "obj", "iobj", "obl", "nmod", "csubj"}
    spans = {}
    for i, token in enumerate(document):
        if input_class(token) != "COMP":
            continue
        # Walk upwards from the marker, not to the nearest surface verb.
        chain, seen, cursor = [], {i}, parents.get(i)
        while cursor is not None and cursor not in seen:
            seen.add(cursor)
            chain.append(cursor)
            if document[cursor].deprel.split(":")[0] in clause_relations:
                break
            cursor = parents.get(cursor)
        else:
            if cursor is not None:
                issue("dependency_cycle", i)
        root = next((j for j in chain if document[j].deprel.split(":")[0] in clause_relations), None)
        if root is None:
            issue("missing_clause_head", i)
            continue
        parent = parents.get(i)
        direct_clause_attachment = parent == root
        relative_determiner_attachment = (
            token.lemma.lower() in {"which", "whose"}
            and token.deprel.split(":")[0] == "det" and parent is not None
            and parents.get(parent) == root
            and document[parent].deprel.split(":")[0] in clause_argument_relations)
        if not (direct_clause_attachment or relative_determiner_attachment):
            issue("non_clause_marker_attachment", i, root=int(root),
                  deprel=token.deprel, parent=int(parent) if parent is not None else None)
            continue
        members = descendants(root)
        if i not in members:
            issue("marker_outside_subtree", i, root=int(root))
            continue
        content = sorted(j for j in members if document[j].upos != "PUNCT")
        if not content:
            issue("empty_clause_subtree", i)
            continue
        end = content[-1]
        if content[0] < i:
            issue("late_marker", i, left_edge=int(content[0]))
        if any(j not in members and document[j].upos != "PUNCT" for j in range(i, end + 1)):
            issue("nonprojective_subtree", i, right_edge=int(end))
        if end <= i:
            issue("impossible_closure", i, reason="no_child_tokens_after_marker")
            continue
        spans[i] = end + 1

    stack = []  # (marker index, closing index, parent role, parent predicate-seen)
    role = "START"
    predicate_seen = False
    last_action = "STAY"
    boundary_pending = False
    contexts = []
    for i in range(size + 1):
        if boundary_pending:
            role, predicate_seen, last_action = "START", False, "STAY"
            boundary_pending = False
        depths[i] = len(stack)
        contexts.append({"role": role, "depth": len(stack), "last_action": last_action,
                         "parent_role": stack[-1][2] if stack else None,
                         "predicate_seen": predicate_seen,
                         "parent_predicate_seen": stack[-1][3] if stack else False})
        if i == size:
            for marker, close, _, _ in stack:
                issue("impossible_closure", marker, reason="unclosed_before_eos", closing_position=int(close))
            break
        token = document[i]
        due = [frame for frame in stack if frame[1] == i]
        popped = False
        if due:
            if stack[-1][1] != i:
                issue("impossible_closure", i, reason="crossing_subtrees")
            else:
                _, _, role, predicate_seen = stack.pop()
                actions[i] = "POP"
                popped = True
                last_action = "POP"
                counts["POP"] += 1
                if len(due) > 1:
                    issue("impossible_closure", i, reason="multiple_pops_on_one_token", count=len(due))
                if token.text != "," and token.text not in HARD and token.text not in BOUNDARY_WORDS:
                    counts["implicit_closure"] += 1
        if i in spans:
            if popped:
                issue("impossible_closure", i, reason="pop_push_collision")
            elif role not in PUSH_ROLES:
                issue("invalid_push_state", i, state=role)
            elif len(stack) >= d_max - 1:
                issue("depth_overflow", i, depth=len(stack))
            else:
                actions[i] = "PUSH"
                stack.append((i, spans[i], role, predicate_seen))
                role = "REL"
                predicate_seen = False
                last_action = "PUSH"
                counts["PUSH"] += 1
        if actions[i] == "SWAP":
            if token.role not in ROLES:
                raise ValueError(f"Unknown gold role at position {i}: {token.role!r}")
            role = token.role
            last_action = "SWAP"
        if token.upos in {"VERB", "AUX"}:
            predicate_seen = True
        if token.text in HARD and stack and not popped:
            issue("nested_hard_boundary", i, depth=len(stack))
        boundary_pending = bool(token.text in HARD or token.text in BOUNDARY_WORDS) and not stack
    report = {"counts": dict(counts), "issues": issues, "tokens": size,
              "label_count": len(actions), "max_depth": max(depths, default=0),
              "head_indexing": "one-based UD, 0=root",
              "pop_position": "first token after subtree, before consumption"}
    return GoldActions(actions, depths, contexts, report)


def gold_action_features(document, labels, vectors, automaton=None, return_actions=False):
    """Causal pre-token features under gold labels and runtime stack constraints."""
    document = tuple(document)
    if len(labels) != len(document) + 1 or len(labels.contexts) != len(labels):
        raise ValueError("Gold action labels and contexts must align with document plus EOS")
    automaton = Automaton(vectors, vectors.config) if automaton is None else automaton
    state = State(vectors, automaton, vectors.config)
    features, executable_actions = [], []
    for position, token in enumerate((*document, EOS_TOKEN)):
        state.prepare_next()
        features.append(state.phi(token))
        if token.text == "EOS":
            executable_actions.append(labels[position])
            break
        action = labels[position]
        previous_sample = automaton._rollout_sample
        automaton._rollout_sample = (token.role, action)
        try:
            transition = state.advance(token, predicted_role=token.role,
                                       predicted_concept=vectors.vocabulary.concept(token),
                                       boundary=(token.text in HARD or token.text in BOUNDARY_WORDS),
                                       forced_action=action)
        finally:
            automaton._rollout_sample = previous_sample
        executable_actions.append(transition["action"])
    feature_array = np.asarray(features, dtype=np.float64)
    return (feature_array, executable_actions) if return_actions else feature_array


def _st_local_ce(logits, target, rng, tau):
    """Hard forward categorical CE, soft Gumbel-CE tangent for THIS step only.

    log(hard[target]) alone gives infinities/zero clamped gradients. Instead, a
    zero-valued tangent term transports d(-log soft[target])/d soft through the
    genuine hard-minus-detached-soft ST sample. Thus the forward sample/loss are
    hard, while the backward derivative is exactly relaxed local CE (not a
    straight-through argmax mislabeled as sampling, nor ordinary CE plus noise).
    Torch objects returned here are ephemeral and never enter organism state.
    """
    import torch

    noise = torch.tensor(rng.gumbel(size=logits.numel()), dtype=logits.dtype, device=logits.device)
    soft = torch.softmax((logits + noise) / tau, dim=0)
    hard = torch.nn.functional.one_hot(soft.argmax(), num_classes=logits.numel()).to(logits.dtype)
    straight = hard + (soft - soft.detach())
    tiny = torch.finfo(logits.dtype).tiny
    target_vector = torch.nn.functional.one_hot(
        torch.tensor(target, device=logits.device), num_classes=logits.numel()).to(logits.dtype)
    tangent = -target_vector / soft.detach().clamp_min(tiny)
    hard_loss = -torch.log(hard[target].clamp_min(tiny))
    loss = hard_loss + torch.sum((straight - straight.detach()) * tangent)
    return loss, straight, soft


def action_class_weights(action_labels):
    """Square-root inverse-frequency weights with mean training weight one."""
    counts = Counter(action for document in action_labels for action in document)
    unknown = set(counts) - set(ACTIONS)
    if unknown:
        raise ValueError(f"Unknown stack-action labels: {sorted(unknown)}")
    total = sum(counts.values())
    active = [action for action in ACTIONS if counts[action]]
    if total == 0 or not active:
        raise ValueError("Action weighting requires at least one labeled transition")
    raw = {action: math.sqrt(total / (len(active) * counts[action])) for action in active}
    mean = sum(counts[action] * raw[action] for action in active) / total
    return {action: raw[action] / mean for action in active}, dict(counts)


class Automaton:
    def __init__(self, vectors, config):
        self.vectors, self.config = vectors, config
        self.trained = config.automaton == "trained"
        self.joint_trained = False
        self.frozen = False
        self.updates = 0
        self.counters = Counter()
        self._rollout_sample = None
        with (ASSETS / "t_manual_v2.0.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.table = {(row["state"], row["input_class"]): (row["next_state"], row["action"]) for row in rows}
        expected = {(role, cls) for role in ROLES for cls in INPUTS}
        if len(rows) != 90 or set(self.table) != expected:
            raise ValueError("The manual asset must contain exactly 90 unique state/input rows")
        if any(role not in ROLES or action not in ACTIONS for role, action in self.table.values()):
            raise ValueError("Invalid manual transition")
        # Independent deterministic stream, not a repeated prefix of the vector RNG.
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, 1]))
        self.W_1 = rng.normal(0.0, math.sqrt(1.0 / config.d_phi), (256, config.d_phi))
        self.W_1 /= np.linalg.norm(self.W_1, axis=0, keepdims=True)
        self.W_state = np.zeros((10, 256))
        self.W_act = np.zeros((4, 256))
        self.W_joint = np.zeros((len(ROLES) * len(ACTIONS), 256))
        if config.learning != "ff":
            self.W_1.setflags(write=False)
        self.report = {"trained": self.trained, "frozen": False, "updates": 0,
                       "joint_trained": False, "seed": config.seed,
                       "learning": config.learning}

    def manual_successor(self, role, token):
        if role not in ROLES:
            raise ValueError(f"Unknown state {role!r}")
        if token.text == "EOS" or role == "EOS":
            return "EOS", "STAY"
        return self.table[role, input_class(token)]

    def probabilities(self, state, token):
        if not self.trained:
            role, action = self.manual_successor(state.r, token)
            return onehot(role), onehot(action, ACTIONS)
        return self.probabilities_from_phi(state.phi(token))

    def probabilities_from_phi(self, phi):
        if not self.trained:
            raise RuntimeError("Manual automata do not have learned head probabilities")
        hidden = np.maximum(self.W_1 @ np.asarray(phi, dtype=np.float64), 0.0)

        def softmax(logits):
            values = np.exp(logits - np.max(logits))
            return values / values.sum()

        return softmax(self.W_state @ hidden), softmax(self.W_act @ hidden)

    def joint_probabilities_from_phi(self, phi):
        if not self.trained:
            raise RuntimeError("Manual automata do not have learned joint probabilities")
        if not self.joint_trained:
            role_probs, action_probs = self.probabilities_from_phi(phi)
            return np.outer(role_probs, action_probs)
        hidden = np.maximum(self.W_1 @ np.asarray(phi, dtype=np.float64), 0.0)
        logits = self.W_joint @ hidden
        probabilities = np.exp(logits - np.max(logits))
        probabilities /= probabilities.sum()
        return probabilities.reshape(len(ROLES), len(ACTIONS))

    def joint_probabilities(self, state, token):
        if not self.trained:
            role, action = self.manual_successor(state.r, token)
            result = np.zeros((len(ROLES), len(ACTIONS)), dtype=np.float64)
            result[ROLES.index(role), ACTIONS.index(action)] = 1.0
            return result
        return self.joint_probabilities_from_phi(state.phi(token))

    def joint_probabilities_for_tokens(self, state, candidates):
        """Vectorized per-candidate role/action distributions for decoder scoring."""
        candidates = tuple(candidates)
        if not candidates:
            return {}
        if not self.trained or not self.joint_trained:
            return {word: self.joint_probabilities(state, token) for word, token in candidates}
        features = np.asarray([state.phi(token) for _, token in candidates], dtype=np.float64)
        hidden = np.maximum(features @ self.W_1.T, 0.0)
        logits = hidden @ self.W_joint.T
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return {word: row.reshape(len(ROLES), len(ACTIONS))
                for (word, _), row in zip(candidates, probabilities)}

    def _fallback(self, state, token, role, action):
        manual_role, manual_action = self.manual_successor(state.r, token)
        if token.text == "EOS" or state.r == "EOS":
            return manual_role, manual_action
        if input_class(token) == "PUNCT":
            # A trained POP can close a child at punctuation; the table cannot.
            result = manual_role, "POP" if action == "POP" else manual_action
        elif role in {"START", "BOUNDARY", "EOS"} and role != manual_role:
            result = manual_role, action
        else:
            result = role, action  # IOBJ and all other learned content roles survive.
        if result != (role, action):
            self.counters["manual_fallback"] += 1
        return result

    def predict(self, state, token):
        if self._rollout_sample is not None:
            role, action = self._rollout_sample
        elif not self.trained:
            return self.manual_successor(state.r, token)
        elif not self.joint_trained:
            states, actions = self.probabilities(state, token)
            role, action = ROLES[int(states.argmax())], ACTIONS[int(actions.argmax())]
        else:
            pair = int(self.joint_probabilities(state, token).argmax())
            role, action = ROLES[pair // len(ACTIONS)], ACTIONS[pair % len(ACTIONS)]
        return self._fallback(state, token, role, action)

    def freeze(self):
        for array in (self.W_1, self.W_state, self.W_act, self.W_joint):
            array.setflags(write=False)
        self._rollout_sample = None
        self.frozen = True
        self.report.update(frozen=True, updates=self.updates,
                           joint_trained=self.joint_trained)
        # alpha belongs to the e-prop/bank owner, which freezes it after its train phase.

    def fit(self, documents, token_sampler=None):
        if self.frozen:
            raise RuntimeError("Automaton is frozen after train")
        documents = tuple(tuple(document) for document in documents)
        if not documents:
            raise ValueError("Local training requires at least one document")
        sampling_rate = self.config.scheduled_sampling_rate
        if sampling_rate and token_sampler is None:
            raise ValueError("Scheduled sampling requires a train-only decoder sampler")
        labels = [gold_actions(document, self.config.d_max) for document in documents]
        self.report["gold_action_reports"] = [label.report for label in labels]
        if not self.trained:
            self.report.update(epochs=0, loss_by_epoch=[], update_norms={
                "W_1": [], "W_state": [], "W_act": [], "W_joint": []})
            self.freeze()
            return self.report

        gold_feature_rows, executable_action_labels = [], []
        constrained_gold_actions = Counter()
        for document, document_labels in zip(documents, labels):
            features, executable = gold_action_features(
                document, document_labels, self.vectors, automaton=self, return_actions=True)
            gold_feature_rows.append(features)
            executable_action_labels.append(executable)
            constrained_gold_actions.update(
                f"{gold}->{actual}" for gold, actual in zip(document_labels, executable)
                if gold != actual)
        gold_action_counts = Counter(action for label in labels for action in label)
        executable_action_counts = Counter(action for label in executable_action_labels for action in label)
        action_weights, _ = action_class_weights(executable_action_labels)

        # Lazy CPU-only tensors: no import, allocation or global torch setting in inference.
        import torch
        import torch.nn.functional as functional

        initial = {name: getattr(self, name).copy()
                   for name in ("W_1", "W_state", "W_act", "W_joint")}
        w1 = torch.tensor(self.W_1, dtype=torch.float64, requires_grad=self.config.learning == "ff")
        ws = torch.tensor(self.W_state, dtype=torch.float64, requires_grad=True)
        wa = torch.tensor(self.W_act, dtype=torch.float64, requires_grad=True)
        wj = torch.tensor(self.W_joint, dtype=torch.float64, requires_grad=True)
        order_rng = np.random.default_rng(np.random.SeedSequence([self.config.seed, 2]))
        rng = np.random.default_rng(np.random.SeedSequence([self.config.seed, 3]))
        corruption_rng = np.random.default_rng(np.random.SeedSequence([self.config.seed, 4]))
        norms = {"W_1": [], "W_state": [], "W_act": [], "W_joint": []}
        losses, hard_losses, ff_losses = [], [], []
        orders, ff_pairs = [], []
        sampled_roles, sampled_actions, executed_roles, executed_actions = Counter(), Counter(), Counter(), Counter()
        constrained = Counter()
        st_errors, head_gradient_norms = [], []
        scheduled_epochs = []
        self.counters.clear()
        try:
            for epoch_index in range(self.config.epochs):
                order = order_rng.permutation(len(documents)).tolist()
                orders.append(order)
                epoch_loss = epoch_hard = epoch_ff = 0.0
                steps = 0
                scheduled_active = bool(sampling_rate and epoch_index > 0)
                scheduled_counts = Counter()
                for doc_id in order:
                    state = State(self.vectors, self, self.config)
                    previous_node = None
                    for position, gold_token in enumerate((*documents[doc_id], EOS_TOKEN)):
                        token = gold_token
                        sampled_role = sampled_concept = sampled_boundary = sampled_action = None
                        if gold_token.text != "EOS":
                            scheduled_counts["tokens_seen"] += 1
                            if scheduled_active:
                                scheduled_counts["eligible_tokens"] += 1
                                if rng.random() < sampling_rate:
                                    scheduled_counts["prediction_attempts"] += 1
                                    choice, candidate, info = token_sampler.step(state, previous_node)
                                    if choice is not None:
                                        previous_node = info["retrieval"].node
                                    if choice is None:
                                        scheduled_counts["fallback_no_candidate"] += 1
                                    elif choice[0] == "EOS":
                                        scheduled_counts["fallback_eos"] += 1
                                    elif choice[0] == "BOUNDARY_CANDIDATE":
                                        scheduled_counts["fallback_synthetic_boundary"] += 1
                                    elif candidate is None or candidate.text != choice[0]:
                                        scheduled_counts["fallback_invalid_candidate"] += 1
                                    else:
                                        token = candidate
                                        sampled_role, sampled_concept = choice[1], choice[2]
                                        sampled_action = info.get("predicted_action")
                                        sampled_boundary = bool(
                                            choice[3] == "BOUNDARY" or token.text in HARD
                                            or token.text in BOUNDARY_WORDS)
                                        scheduled_counts["predicted_tokens"] += 1
                                if token is gold_token:
                                    scheduled_counts["gold_tokens"] += 1
                                    # A gold splice breaks the retrieved record path.
                                    previous_node = None
                        state.prepare_next()
                        live_feature = state.phi(token)
                        # Default local supervision sees causal gold replay. During
                        # opt-in scheduled-sampling epochs, live predicted prefixes
                        # are used so the model also learns the perturbed trajectory.
                        feature = (live_feature if scheduled_active
                                   else gold_feature_rows[doc_id][position])
                        phi_action = torch.tensor(feature, dtype=torch.float64)
                        phi_role = phi_action
                        target_role = "EOS" if gold_token.text == "EOS" else gold_token.role
                        if target_role not in ROLES:
                            raise ValueError(f"Unknown training role: {target_role!r}")
                        target_state = ROLES.index(target_role)
                        training_action = executable_action_labels[doc_id][position]
                        target_action = ACTIONS.index(training_action)
                        target_joint = target_state * len(ACTIONS) + target_action
                        action_weight = action_weights[training_action]
                        ff_delta_norm = 0.0
                        if self.config.learning == "ff":
                            positive_class = INPUTS.index(input_class(token))
                            negative_class = (positive_class + int(corruption_rng.integers(1, len(INPUTS)))) % len(INPUTS)
                            negative = feature.copy()
                            negative[64:128] = self.vectors.E_in[negative_class]
                            negative_phi = torch.tensor(negative, dtype=torch.float64)
                            positive_hidden = functional.relu(w1 @ phi_action)
                            negative_hidden = functional.relu(w1 @ negative_phi)
                            positive_goodness = functional.logsigmoid(2 * positive_hidden - self.config.ff_theta).sum()
                            negative_goodness = functional.logsigmoid(2 * negative_hidden - self.config.ff_theta).sum()
                            goodness_loss = functional.softplus(negative_goodness - positive_goodness)
                            grad1, = torch.autograd.grad(goodness_loss, (w1,))
                            delta1 = -self.config.eta_r * grad1
                            with torch.no_grad():
                                w1.add_(delta1)
                            ff_delta_norm = float(torch.linalg.vector_norm(delta1))
                            epoch_ff += float(goodness_loss.detach())
                            ff_pairs.append([positive_class, negative_class])
                        # Detached reservoir output prevents either CE head from training W1.
                        hidden_role = functional.relu(w1 @ phi_role).detach()
                        hidden_action = functional.relu(w1 @ phi_action).detach()
                        state_loss, state_sample, state_soft = _st_local_ce(
                            ws @ hidden_role, target_state, rng, self.config.tau_gumbel)
                        action_loss, action_sample, action_soft = _st_local_ce(
                            wa @ hidden_action, target_action, rng, self.config.tau_gumbel)
                        joint_loss, joint_sample, joint_soft = _st_local_ce(
                            wj @ hidden_action, target_joint, rng, self.config.tau_gumbel)
                        loss = 0.5 * (state_loss + action_weight * action_loss) + action_weight * joint_loss
                        grad_s, grad_a, grad_j = torch.autograd.grad(loss, (ws, wa, wj))
                        delta_s, delta_a, delta_j = (-self.config.eta_r * grad_s,
                                                     -self.config.eta_r * grad_a,
                                                     -self.config.eta_r * grad_j)
                        with torch.no_grad():
                            ws.add_(delta_s)
                            wa.add_(delta_a)
                            wj.add_(delta_j)
                        norms["W_1"].append(ff_delta_norm)
                        norms["W_state"].append(float(torch.linalg.vector_norm(delta_s)))
                        norms["W_act"].append(float(torch.linalg.vector_norm(delta_a)))
                        norms["W_joint"].append(float(torch.linalg.vector_norm(delta_j)))
                        head_gradient_norms.append(float(torch.sqrt(
                            grad_s.square().sum() + grad_a.square().sum() + grad_j.square().sum())))
                        joint_choice = int(joint_sample.detach().argmax())
                        sample_r = ROLES[joint_choice // len(ACTIONS)]
                        sample_a = ACTIONS[joint_choice % len(ACTIONS)]
                        sampled_roles[sample_r] += 1
                        sampled_actions[sample_a] += 1
                        st_errors.append(max(float((state_sample.detach() - state_sample.detach().round()).abs().max()),
                                             float((action_sample.detach() - action_sample.detach().round()).abs().max()),
                                             float((joint_sample.detach() - joint_sample.detach().round()).abs().max())))
                        epoch_hard += float(loss.detach())
                        tiny = torch.finfo(torch.float64).tiny
                        epoch_loss += float((-0.5 * torch.log(state_soft[target_state].clamp_min(tiny))
                                             - 0.5 * action_weight * torch.log(
                                                 action_soft[target_action].clamp_min(tiny))
                                             - action_weight * torch.log(
                                                 joint_soft[target_joint].clamp_min(tiny))).detach())
                        # Only sampled outputs are supplied to the live transition; gold
                        # action/role/closure are strictly loss targets, never rollout inputs.
                        self._rollout_sample = (sample_r, sample_a)
                        try:
                            if sampled_role is None and sampled_concept is None and sampled_boundary is None:
                                result = state.advance(token)
                            else:
                                result = state.advance(token, predicted_role=sampled_role,
                                                       predicted_concept=sampled_concept,
                                                       boundary=sampled_boundary,
                                                       forced_action=sampled_action,
                                                       predicted_state_role=sampled_role)
                        finally:
                            self._rollout_sample = None
                        executed_roles[result["next_role"]] += 1
                        executed_actions[result["action"]] += 1
                        self.updates += 1
                        steps += 1
                    constrained.update(state.counters)
                losses.append(epoch_loss / steps)
                hard_losses.append(epoch_hard / steps)
                ff_losses.append(epoch_ff / steps)
                # The next scheduled-sampling epoch must decode with the heads
                # learned during this warmup/current epoch, not the stale init.
                self.W_1 = w1.detach().numpy().copy()
                self.W_state = ws.detach().numpy().copy()
                self.W_act = wa.detach().numpy().copy()
                self.W_joint = wj.detach().numpy().copy()
                if sampling_rate:
                    eligible = scheduled_counts["eligible_tokens"]
                    scheduled_epochs.append({"epoch": epoch_index + 1,
                        "active": scheduled_active, **dict(scheduled_counts),
                        "effective_prediction_rate": (scheduled_counts["predicted_tokens"] / eligible
                                                       if eligible else 0.0)})
        finally:
            self._rollout_sample = None
        self.W_1 = w1.detach().numpy().copy()
        self.W_state = ws.detach().numpy().copy()
        self.W_act = wa.detach().numpy().copy()
        self.W_joint = wj.detach().numpy().copy()
        self.joint_trained = True
        pop_probability_rows = []
        pop_correct = 0
        joint_pop_probability_rows = []
        conditional_pop_probability_rows = []
        joint_pop_correct = 0
        joint_pair_pop_correct = 0
        for doc_id, (features, targets) in enumerate(zip(gold_feature_rows, executable_action_labels)):
            target_tokens = (*documents[doc_id], EOS_TOKEN)
            for feature, target, target_token in zip(features, targets, target_tokens):
                if target != "POP":
                    continue
                target_role = "EOS" if target_token.text == "EOS" else target_token.role
                _, action_probs = self.probabilities_from_phi(feature)
                pop_probability_rows.append(float(action_probs[ACTIONS.index("POP")]))
                pop_correct += int(ACTIONS[int(action_probs.argmax())] == "POP")
                pair_probs = self.joint_probabilities_from_phi(feature)
                marginal_actions = pair_probs.sum(axis=0)
                role_index = ROLES.index(target_role)
                conditional = pair_probs[role_index]
                conditional_pop_probability_rows.append(float(
                    conditional[ACTIONS.index("POP")] / max(float(conditional.sum()), 1e-300)))
                joint_pop_probability_rows.append(float(marginal_actions[ACTIONS.index("POP")]))
                joint_pop_correct += int(ACTIONS[int(marginal_actions.argmax())] == "POP")
                pair_best = int(pair_probs.argmax())
                joint_pair_pop_correct += int(pair_best % len(ACTIONS) == ACTIONS.index("POP"))
        pop_probability_rows = np.asarray(pop_probability_rows, dtype=np.float64)
        joint_pop_probability_rows = np.asarray(joint_pop_probability_rows, dtype=np.float64)
        conditional_pop_probability_rows = np.asarray(conditional_pop_probability_rows, dtype=np.float64)
        self.report.update(
            epochs=self.config.epochs, updates=self.updates, batch=1, bptt=False,
            joint_trained=self.joint_trained,
            learning_rate=self.config.eta_r, temperature=self.config.tau_gumbel,
            loss="hard categorical forward; Gumbel-relaxed local CE backward; square-root inverse-frequency weights over executable actions",
            gold_action_counts=dict(gold_action_counts),
            executable_action_counts=dict(executable_action_counts),
            constrained_gold_action_counts=dict(constrained_gold_actions),
            action_class_weights=action_weights,
            training_gold_POP_probe={
                "support": int(pop_probability_rows.size),
                "argmax_correct": int(pop_correct),
                "argmax_recall": float(pop_correct / max(pop_probability_rows.size, 1)),
                "mean_POP_probability": float(pop_probability_rows.mean()) if pop_probability_rows.size else 0.0,
                "median_POP_probability": float(np.median(pop_probability_rows)) if pop_probability_rows.size else 0.0,
                "p10_POP_probability": float(np.quantile(pop_probability_rows, 0.10)) if pop_probability_rows.size else 0.0,
                "p90_POP_probability": float(np.quantile(pop_probability_rows, 0.90)) if pop_probability_rows.size else 0.0,
            },
            joint_training_gold_POP_probe={
                "support": int(joint_pop_probability_rows.size),
                "marginal_action_argmax_recall": float(joint_pop_correct / max(joint_pop_probability_rows.size, 1)),
                "pair_argmax_POP_recall": float(joint_pair_pop_correct / max(joint_pop_probability_rows.size, 1)),
                "mean_marginal_POP_probability": float(joint_pop_probability_rows.mean()) if joint_pop_probability_rows.size else 0.0,
                "mean_POP_probability_conditioned_on_gold_role": float(conditional_pop_probability_rows.mean()) if conditional_pop_probability_rows.size else 0.0,
            },
            action_training_context="Heads train on causal gold-replayed phi by default; optional scheduled-sampling epochs use live rollout phi. Impossible gold stack actions are remapped to the constrained transition and counted.",
            joint_training_context="A 40-way role-action head is trained on (gold role, executable action); inference uses its joint argmax and decoder word scores are conditioned on the retrieved role tuple.",
            loss_by_epoch=losses, hard_forward_loss_by_epoch=hard_losses,
            ff_loss_by_epoch=ff_losses, update_norms=norms,
            weight_delta_norm={name: float(np.linalg.norm(getattr(self, name) - before))
                               for name, before in initial.items()},
            head_gradient_norms=head_gradient_norms, st_hard_max_error=max(st_errors, default=0.0),
            st_samples=len(st_errors), sampled_state_counts=dict(sampled_roles),
            sampled_action_counts=dict(sampled_actions), executed_state_counts=dict(executed_roles),
            executed_action_counts=dict(executed_actions), counters=dict(constrained + self.counters),
            document_orders=orders, ff_corruption_pairs=ff_pairs,
            ff_rule="softplus(G_negative-G_positive); G=sum(logsigmoid(2*ReLU(W1*phi)-theta))",
            initialization="column-normalized random W1; zero heads; independent SeedSequence streams",
            depletion_gate="pre-transition inherited state/type permission; predicted token role owns actual debit",
            rel_gate="START permission row for a newly opened embedded clause",
            alpha_owner="main/model e-prop window, not the automaton",
        )
        if sampling_rate:
            self.report["scheduled_sampling"] = {
                "requested_rate": sampling_rate,
                "warmup_epochs": 1,
                "activation": "decoder-sampled token inputs begin after one gold-input epoch",
                "target_policy": "gold role and dependency-derived action remain loss targets at each position",
                "state_policy": "accepted predicted surfaces carry decoder role/concept/boundary fields; head samples still drive automaton transitions",
                "fallback_policy": "nonterminal EOS, synthetic boundary, no candidate, or mismatched candidate uses gold surface; every fallback is counted",
                "epochs": scheduled_epochs,
                "total_predicted_tokens": sum(row.get("predicted_tokens", 0) for row in scheduled_epochs),
                "total_prediction_attempts": sum(row.get("prediction_attempts", 0) for row in scheduled_epochs),
                "total_fallbacks": sum(value for row in scheduled_epochs for key, value in row.items()
                                        if key.startswith("fallback_")),
            }
        self.freeze()
        return self.report
