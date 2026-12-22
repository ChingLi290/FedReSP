"""Hard FedReLa refresh auditing and a fixed-teacher head-class KL loss.

Torch is imported lazily; schedule and cache validation use only stdlib.
"""
import math


SCHEMA = "fedrela_hard_pair_v1"


def head_class_ids_from_counts(counts):
    """Protect classes with strictly more than 100 original training samples.

    Input is the global training-label histogram only.  The official evaluation
    head group uses a different rule and must not determine this training gate.
    Returned class IDs keep their original class-index order.
    """
    counts = [float(value) for value in counts]
    if not counts or any(not math.isfinite(value) or value < 0 for value in counts):
        raise ValueError("Class counts must be finite, nonnegative and nonempty")
    return [class_id for class_id, count in enumerate(counts) if count > 100]


def relabel_action(round_idx, start=180, refresh_rounds=5):
    if not isinstance(round_idx, int) or not isinstance(start, int):
        raise ValueError("round_idx and start must be integers")
    if not isinstance(refresh_rounds, int) or refresh_rounds < 1:
        raise ValueError("refresh_rounds must be a positive integer")
    if round_idx < start:
        return "inactive"
    return "refresh" if round_idx < start + refresh_rounds else "reuse"


def refresh_required(round_idx, start=180, refresh_rounds=5):
    return relabel_action(round_idx, start, refresh_rounds) == "refresh"


def expected_refresh_round(round_idx, start=180, refresh_rounds=5):
    return None if relabel_action(round_idx, start, refresh_rounds) == "inactive" else min(round_idx, start + refresh_rounds - 1)


def build_hard_targets(pred_dict, relabel_flag, *, client_id, refresh_round):
    """Bind the unchanged candidate selector's output to original dataset labels."""
    records, source_counts, effective_counts = {}, {}, {}
    for _, (_, source) in pred_dict.items():
        source = int(source)
        source_counts[str(source)] = source_counts.get(str(source), 0) + 1
        effective_counts[str(source)] = effective_counts.get(str(source), 0) + 1
    for sample_key, target in relabel_flag.items():
        if sample_key not in pred_dict:
            raise ValueError("Selected sample missing from predictions: " + str(sample_key))
        probabilities, source = pred_dict[sample_key]
        source, target = int(source), int(target)
        if source == target or not 0 <= source < len(probabilities) or not 0 <= target < len(probabilities):
            raise ValueError("Invalid hard relabel class pair")
        records[str(sample_key)] = {"source_class": source, "target_class": target}
        effective_counts[str(source)] -= 1
        effective_counts[str(target)] = effective_counts.get(str(target), 0) + 1
    return {
        "schema": SCHEMA, "client_id": int(client_id), "refresh_round": int(refresh_round),
        "hard_targets": records, "source_class_histogram": source_counts,
        "effective_class_counts": effective_counts,
        "hard_stats": {"sample_count": len(pred_dict), "selected_count": len(records),
                       "unselected_count": len(pred_dict) - len(records),
                       "candidate_target_mass": len(records),
                       "total_target_mass": sum(effective_counts.values())},
    }


def validate_hard_cache(info, *, client_id, refresh_round, class_num):
    if info.get("schema") != SCHEMA:
        raise ValueError("Hard-label cache schema mismatch")
    if info.get("client_id") != int(client_id) or info.get("refresh_round") != int(refresh_round):
        raise ValueError("Hard-label cache client or refresh-round mismatch")
    flags, records = info.get("relabel_flag", {}), info.get("hard_targets", {})
    if set(flags) != set(records):
        raise ValueError("Selected IDs and original-label bindings disagree")
    counts = info["source_class_histogram"]
    if any(not isinstance(v, int) or v < 0 or not 0 <= int(k) < class_num for k, v in counts.items()):
        raise ValueError("Invalid original class histogram")
    expected = dict(counts)
    for key, record in records.items():
        source, target = record["source_class"], record["target_class"]
        if not isinstance(source, int) or not isinstance(target, int):
            raise ValueError("Cached classes must be integers")
        if not 0 <= source < class_num or not 0 <= target < class_num or source == target:
            raise ValueError("Invalid cached class pair")
        if int(flags[key]) != target or str(source) not in expected:
            raise ValueError("Candidate target or original source binding mismatch")
        expected[str(source)] -= 1
        expected[str(target)] = expected.get(str(target), 0) + 1
    if expected != info.get("effective_class_counts") or any(v < 0 for v in expected.values()):
        raise ValueError("Hard relabel class counts mismatch")
    stats = info["hard_stats"]
    if stats["selected_count"] != len(records) or stats["sample_count"] != sum(counts.values()):
        raise ValueError("Hard relabel sample counts mismatch")
    if sum(expected.values()) != stats["sample_count"] or stats["total_target_mass"] != stats["sample_count"]:
        raise ValueError("Hard targets must retain one unit of target mass per sample")
    return info


def batch_hard_targets(original_labels, sample_indices, cache):
    if len(sample_indices) != original_labels.numel():
        raise ValueError("Sample IDs and labels have different lengths")
    targets, selected = original_labels.clone(), 0
    for position, sample_id in enumerate(sample_indices):
        key = str(sample_id)  # Preserve the upstream collect_Q index convention.
        record = cache["hard_targets"].get(key)
        if record is None:
            if key in cache["relabel_flag"]:
                raise ValueError("Selected sample has no original-label binding: " + key)
            continue
        if int(original_labels[position].item()) != record["source_class"]:
            raise ValueError("Original label differs from saved binding: " + key)
        targets[position] = record["target_class"]
        selected += 1
    return targets, selected


def _assert_frozen_eval_teacher(model, head):
    if model is None or head is None:
        raise ValueError("Positive-weight head distillation requires a fixed teacher")
    for module in (model, head):
        if any(child.training for child in module.modules()):
            raise ValueError("Teacher and all its submodules must remain in eval mode")
        if any(parameter.requires_grad for parameter in module.parameters()):
            raise ValueError("Teacher parameters must have requires_grad=False")


def snapshot_teacher_state(model, head):
    """Cheap in-process mutation check; the runner separately hashes all weights."""
    _assert_frozen_eval_teacher(model, head)
    versions, buffers = {}, {}
    for prefix, module in (("model", model), ("head", head)):
        for name, parameter in module.named_parameters():
            versions[prefix + "/" + name] = (parameter.data_ptr(), parameter._version,
                                               str(parameter.dtype), tuple(parameter.shape))
        for name, buffer in module.named_buffers():
            buffers[prefix + "/" + name] = buffer.detach().clone()
    return {"versions": versions, "buffers": buffers}


def assert_teacher_unchanged(model, head, snapshot):
    import torch

    _assert_frozen_eval_teacher(model, head)
    current_versions, current_buffers = {}, {}
    for prefix, module in (("model", model), ("head", head)):
        for name, parameter in module.named_parameters():
            current_versions[prefix + "/" + name] = (parameter.data_ptr(), parameter._version,
                                                       str(parameter.dtype), tuple(parameter.shape))
            if parameter.grad is not None:
                raise RuntimeError("Frozen teacher unexpectedly has a gradient")
        for name, buffer in module.named_buffers():
            current_buffers[prefix + "/" + name] = buffer
    if current_versions != snapshot["versions"] or set(current_buffers) != set(snapshot["buffers"]):
        raise RuntimeError("Teacher parameters or buffers were replaced/modified")
    if any(not torch.equal(buffer, snapshot["buffers"][key]) for key, buffer in current_buffers.items()):
        raise RuntimeError("Teacher buffer changed during local training")
    return {"teacher_parameter_versions_unchanged": True, "teacher_buffers_unchanged": True,
            "teacher_gradients_absent": True, "teacher_eval_and_frozen": True,
            "teacher_check": "parameter identity/version and exact buffers; runner hashes full state"}


def compute_head_kd(student_logits, images, original_labels, *, teacher_model=None,
                    teacher_head=None, head_class_ids=(), temperature=2.0, weight=1.0):
    """KL(teacher || student) over every class, averaged only over true-head rows."""
    import torch
    import torch.nn.functional as F

    temperature, weight = float(temperature), float(weight)
    if not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(weight) or weight < 0:
        raise ValueError("KD temperature must be positive and weight must be nonnegative and finite")
    if original_labels.ndim != 1 or student_logits.ndim != 2 or len(images) != len(original_labels) or len(student_logits) != len(original_labels):
        raise ValueError("KD batch shapes disagree")
    head_ids = torch.as_tensor(list(head_class_ids), dtype=original_labels.dtype, device=original_labels.device)
    head_mask = (original_labels[:, None] == head_ids[None, :]).any(dim=1)
    head_count = int(head_mask.sum().item())
    stats = {"head_count": head_count, "batch_count": int(len(original_labels)),
             "kd_raw": 0.0, "kd_tscaled": 0.0, "kd_weighted": 0.0,
             "teacher_forward": False, "temperature": temperature, "weight": weight}
    if weight == 0 or head_count == 0:
        return student_logits.sum() * 0.0, stats
    _assert_frozen_eval_teacher(teacher_model, teacher_head)
    with torch.no_grad():
        teacher_features = teacher_model(images[head_mask], latent_output=True)
        teacher_logits = teacher_head(teacher_features)
        teacher_probabilities = F.softmax(teacher_logits / temperature, dim=1)
    if teacher_logits.shape != student_logits[head_mask].shape:
        raise ValueError("Teacher and student must have the same full class space")
    if not bool(torch.isfinite(teacher_probabilities).all()):
        raise ValueError("Non-finite teacher probabilities")
    raw = F.kl_div(F.log_softmax(student_logits[head_mask] / temperature, dim=1),
                   teacher_probabilities, reduction="batchmean")
    scaled, weighted = raw * temperature ** 2, raw * temperature ** 2 * weight
    stats.update(kd_raw=float(raw.detach().item()), kd_tscaled=float(scaled.detach().item()),
                 kd_weighted=float(weighted.detach().item()), teacher_forward=True)
    return weighted, stats


def snapshot_client_teacher_state(model, auxiliary, private):
    """Snapshot the fixed backbone and the two heads used by this client."""
    return {"auxiliary": snapshot_teacher_state(model, auxiliary),
            "private": snapshot_teacher_state(model, private)}


def assert_client_teacher_unchanged(model, auxiliary, private, snapshot):
    auxiliary_check = assert_teacher_unchanged(model, auxiliary, snapshot["auxiliary"])
    private_check = assert_teacher_unchanged(model, private, snapshot["private"])
    keys = ("teacher_parameter_versions_unchanged", "teacher_buffers_unchanged",
            "teacher_gradients_absent", "teacher_eval_and_frozen")
    result = {key: auxiliary_check[key] and private_check[key] for key in keys}
    result.update(teacher_check="parameter identity/version and exact buffers; runner hashes full state",
                  teacher_scope="fixed parent backbone, global auxiliary and this client's private head")
    return result


def compute_client_kd(student_aux_logits, student_local_logits, images, original_labels, *,
                      teacher_model=None, teacher_aux=None, teacher_local=None,
                      head_class_ids=(), temperature=2.0, weight=1.0):
    """Distill the full-class sum of auxiliary and client-private logits.

    The caller constructs both student logits from features.detach(), so this
    term trains the two heads without adding a second backbone gradient path.
    No local-test support mask is used in this training loss.
    """
    import torch
    import torch.nn.functional as F

    temperature, weight = float(temperature), float(weight)
    if not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(weight) or weight < 0:
        raise ValueError("Client KD temperature must be positive and weight nonnegative and finite")
    if student_aux_logits.shape != student_local_logits.shape or student_aux_logits.ndim != 2:
        raise ValueError("Auxiliary and private logits must have the same full class space")
    if original_labels.ndim != 1 or len(images) != len(original_labels) or len(student_aux_logits) != len(original_labels):
        raise ValueError("Client KD batch shapes disagree")
    head_ids = torch.as_tensor(list(head_class_ids), dtype=original_labels.dtype, device=original_labels.device)
    head_mask = (original_labels[:, None] == head_ids[None, :]).any(dim=1)
    head_count = int(head_mask.sum().item())
    stats = {"head_count": head_count, "batch_count": int(len(original_labels)),
             "kd_raw": 0.0, "kd_tscaled": 0.0, "kd_weighted": 0.0,
             "teacher_forward": False, "temperature": temperature, "weight": weight}
    if weight == 0 or head_count == 0:
        return (student_aux_logits.sum() + student_local_logits.sum()) * 0.0, stats
    _assert_frozen_eval_teacher(teacher_model, teacher_aux)
    _assert_frozen_eval_teacher(teacher_model, teacher_local)
    with torch.no_grad():
        teacher_features = teacher_model(images[head_mask], latent_output=True)
        teacher_aux_logits = teacher_aux(teacher_features)
        teacher_local_logits = teacher_local(teacher_features)
        expected_shape = student_aux_logits[head_mask].shape
        if teacher_aux_logits.shape != expected_shape or teacher_local_logits.shape != expected_shape:
            raise ValueError("Each client teacher head must match the student's full batch/class shape")
        teacher_logits = teacher_aux_logits + teacher_local_logits
        teacher_probabilities = F.softmax(teacher_logits / temperature, dim=1)
    student_logits = student_aux_logits[head_mask] + student_local_logits[head_mask]
    if teacher_logits.shape != student_logits.shape:
        raise ValueError("Client teacher and student must have the same full class space")
    if not bool(torch.isfinite(teacher_probabilities).all()):
        raise ValueError("Non-finite client teacher probabilities")
    raw = F.kl_div(F.log_softmax(student_logits / temperature, dim=1),
                   teacher_probabilities, reduction="batchmean")
    scaled, weighted = raw * temperature ** 2, raw * temperature ** 2 * weight
    stats.update(kd_raw=float(raw.detach().item()), kd_tscaled=float(scaled.detach().item()),
                 kd_weighted=float(weighted.detach().item()), teacher_forward=True)
    return weighted, stats
