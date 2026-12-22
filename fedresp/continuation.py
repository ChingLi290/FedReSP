"""One hard-label backbone refresh with original-label PM CE and unchanged KD."""
import argparse
import ast
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import time
from datetime import datetime, timezone


def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def source_check(root):
    manifest = json.loads((root / 'SOURCE_MANIFEST.json').read_text())
    for name, expected in manifest['files'].items():
        if digest(root / 'upstream' / name) != expected:
            raise RuntimeError('Upstream source changed: ' + name)
    implementation = json.loads((root / 'IMPLEMENTATION_MANIFEST.json').read_text())
    for name, expected in implementation['files'].items():
        if digest(root / name) != expected:
            raise RuntimeError('Experiment implementation changed: ' + name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--method', choices=['fedrela_hard1_origpm_rbl'], default='fedrela_hard1_origpm_rbl')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--phase', choices=['data', 'train'], required=True)
    cli = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions must remain enabled for protocol validation.')
    root = cli.root.resolve()
    plan = json.loads((root / 'plan.json').read_text(encoding='utf-8-sig'))
    assert plan['protocol_status'] == 'ready'
    refresh_start = int(plan['hard_labels']['refresh_start'])
    refresh_rounds = int(plan['hard_labels']['refresh_rounds'])
    assert refresh_start == 180 and refresh_rounds == 1
    refresh_indices = list(range(refresh_start, refresh_start + refresh_rounds))
    last_refresh_round = refresh_indices[-1]
    assert plan['relabel_start'][cli.method] == 180
    kd_lambda = float(plan['head_kd']['lambda_by_method'][cli.method])
    kd_temperature = float(plan['head_kd']['temperature'])
    assert kd_lambda == {'fedresp': 1.0, 'no-kd': 0.0}[plan['variant']] and kd_temperature == 2.0
    client_kd_lambda = float(plan['client_kd']['lambda_by_method'][cli.method])
    client_kd_temperature = float(plan['client_kd']['temperature'])
    assert client_kd_lambda == kd_lambda
    assert client_kd_temperature == 2.0
    assert plan['methods'] == ['fedrela_hard1_origpm_rbl'] and plan['seeds'] == [cli.seed]
    assert cli.seed in (1, 2, 3)
    assert plan['pm_original_labels'] is True
    assert plan['pm_label_policy'] == 'original_labels'
    assert plan['parameters']['alpha_dirichlet'] in (0.1, 0.3, 10.0)
    assert plan['rbl']['rotation_lr_scale'] == 0.1
    manifest = source_check(root)
    assert manifest['commit'] == plan['source_commit']
    source = root / 'upstream'
    phase_dir = {'data': 'data_checks', 'train': 'runs'}[cli.phase]
    work = root / phase_dir / ('%s_seed%d' % (cli.method, cli.seed))
    work.mkdir(parents=True, exist_ok=False)
    if not (work / 'cifar_lt').exists():
        (work / 'cifar_lt').symlink_to(Path(plan['data_root']), target_is_directory=True)
    for name in ['output/' + plan['parameters']['dataset'], 'output/relabels', 'output/logs', 'audit', 'checkpoints']:
        (work / name).mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(root))
    os.environ['MPLBACKEND'] = 'Agg'
    expected_numerics = {'cudnn_benchmark': False, 'cudnn_deterministic': True,
                         'deterministic_algorithms': True, 'cublas_workspace_config': ':4096:8'}
    assert plan['numerics'] == expected_numerics
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = plan['numerics']['cublas_workspace_config']
    import numpy as np
    import torch
    from rbl import RotatedFixedHead, aggregate_rotated_heads
    from head_kd import refresh_required, expected_refresh_round, head_class_ids_from_counts, validate_hard_cache

    def numerics_state():
        return {'cudnn_benchmark': torch.backends.cudnn.benchmark,
                'cudnn_deterministic': torch.backends.cudnn.deterministic,
                'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}

    def configure_numerics():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        assert numerics_state() == expected_numerics

    configure_numerics()
    parent = None
    reference = Path(plan['reference_root'])
    assert digest(reference / 'plan.json') == plan['reference_plan_sha256']
    parent_path = root / 'parent_checkpoints' / ('seed%d' % cli.seed) / 'round179.pt'
    parent_note = None
    if cli.phase != 'data':
        if not parent_path.is_file():
            raise FileNotFoundError(parent_path)
        parent_sha = digest(parent_path)
        parent_record = json.loads((parent_path.parent / 'PARENT_RECORD.json').read_text())
        assert parent_record['sha256'] == parent_sha
        expected_sha = plan.get('parent_checkpoint_sha256', {}).get(str(cli.seed))
        if expected_sha:
            assert parent_sha == expected_sha, 'Parent file identity changed'
        # Only the known, self-created checkpoint in the pinned reference directory is accepted.
        parent = torch.load(parent_path, map_location='cpu', weights_only=False)
        parent_note = json.loads(parent_path.with_suffix('.json').read_text())
        assert parent['format_version'] == 1
        assert parent['rbl_enabled'] is True and parent['rbl_from_round'] == 0
        assert set(parent['g_head']) == {'B', 'base_weight', 'bias'}
        assert parent['numerics'] == expected_numerics
        assert parent['source_commit'] == plan['source_commit']
        assert parent['plan_sha256'] == plan['reference_plan_sha256']
        assert parent['round_completed'] == 179 and parent['next_round'] == 180
        assert parent['args']['seed'] == cli.seed and parent['args']['id'] == 'fedrela_seed%d_' % cli.seed
        for key, value in plan['parameters'].items():
            assert parent['args'][key] == value, ('Parent scientific parameter differs', key)
        assert parent['args']['relabel_start'] == 180 and not parent['relabel_cache']
        assert len(parent['l_heads']) == 10
        assert [r['round'] for r in parent['metrics_history']] == list(range(180))
        lineage = {'parent_checkpoint': str(parent_path), 'parent_checkpoint_sha256': parent_sha,
                   'parent_plan_sha256': parent['plan_sha256'], 'parent_method': 'fedrela',
                   'parent_completed_rounds': 180, 'new_training_rounds': 20,
                   'aggregation': 'original_sample_weighted_fedavg',
                   'hard_labels': plan['hard_labels'], 'head_kd': plan['head_kd'],
                   'kd_lambda': kd_lambda, 'client_kd': plan['client_kd'],
                   'client_kd_lambda': client_kd_lambda, 'numerics': expected_numerics,
                   'pm_original_labels': True, 'pm_label_policy': 'original_labels', 'rbl': plan['rbl'], 'time': utc()}
        write_json(work / 'PARENT_MANIFEST.json', lineage)

    if cli.phase != 'data' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; training has not started')
    params = dict(plan['parameters'])
    params.update(seed=cli.seed, id='%s_seed%d_' % (cli.method, cli.seed),
                  relabel_start=plan['relabel_start'][cli.method])
    if cli.phase == 'data':
        params['gpu'] = -1
    argv = [str(source / 'fedloge_100.py')]
    for key, value in params.items():
        argv += ['--' + key, str(value)]
    argv += ['--no_plot', '--no_realign_plot', '--save_test_confusion']
    sys.argv = argv
    write_json(work / 'STARTED.json', {'time': utc(), 'phase': cli.phase, 'argv': argv,
               'source_commit': manifest['commit'], 'runner_sha256': digest(__file__),
               'plan_sha256': digest(root / 'plan.json'), 'pid': os.getpid()})
    state = {'started': time.monotonic(), 'last_round_time': time.monotonic(), 'client_rows': [],
             'partition': None, 'rows': [], 'prefix_rows': [], 'raw_states': []}

    def capture_rng():
        return {'python': random.getstate(), 'numpy': np.random.get_state(),
                'torch_cpu': torch.get_rng_state(),
                'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

    def restore_rng(rng):
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch_cpu'])
        if rng['torch_cuda']:
            torch.cuda.set_rng_state_all(rng['torch_cuda'])

    def rng_hash(rng):
        h = hashlib.sha256()
        h.update(pickle.dumps(rng['python'], protocol=4))
        h.update(pickle.dumps(rng['numpy'], protocol=4))
        h.update(rng['torch_cpu'].cpu().numpy().tobytes())
        for tensor in rng['torch_cuda']:
            h.update(tensor.cpu().numpy().tobytes())
        return h.hexdigest()

    def cpu_state(module_or_dict):
        items = module_or_dict.state_dict() if hasattr(module_or_dict, 'state_dict') else module_or_dict
        return {k: v.detach().cpu().clone() for k, v in items.items()}

    def weights_hash(payload):
        h = hashlib.sha256()
        groups = [('model', payload['model']), ('g_head', payload['g_head']), ('g_aux', payload['g_aux'])]
        groups += [('local%d' % i, x) for i, x in enumerate(payload['l_heads'])]
        for name, mapping in groups:
            for key, tensor in sorted(mapping.items()):
                h.update((name + '/' + key + '/' + str(tensor.dtype) + '/' + str(tuple(tensor.shape))).encode())
                h.update(tensor.contiguous().numpy().tobytes())
        return h.hexdigest()

    def audit_rbl_head(head):
        assert torch.equal(head.base_weight.detach().cpu(), parent['g_head']['base_weight'])
        assert torch.equal(head.bias.detach().cpu(), parent['g_head']['bias'])
        assert torch.isfinite(head.B).all().item()
        with torch.no_grad():
            rotation = head.rotation()
            error = (rotation.T @ rotation - torch.eye(rotation.shape[0], device=rotation.device)).abs().max().item()
            gram_error = (head.weight @ head.weight.T - head.base_weight @ head.base_weight.T).abs().max().item()
        assert error < 2e-4 and gram_error < 2e-5, (error, gram_error)
        return {'orthogonality_max_abs': error, 'gram_max_abs': gram_error,
                'B_norm': float(head.B.detach().norm().item()), 'base_and_bias_unchanged': True,
                'B_delta_from_parent': float((head.B.detach().cpu() - parent['g_head']['B']).norm().item())}

    def aggregate_rbl(scope):
        heads = state['rbl_client_heads']
        ids = [int(x) for x in scope['idxs_users']]
        assert len(heads) == len(ids) == 10
        assert [x[0] for x in heads] == ids
        counts = [len(scope['dict_users'][i]) for i in ids]
        scope['g_head'] = aggregate_rotated_heads([h for _, h in heads], counts).to(scope['args'].device)
        expected = sum(h.B.detach().to(scope['args'].device) * (n / sum(counts)) for (_, h), n in zip(heads, counts))
        assert torch.allclose(scope['g_head'].B, expected, rtol=1e-5, atol=1e-7)
        stats = audit_rbl_head(scope['g_head'])
        assert stats['B_norm'] > 0
        write_json(work / ('RBL_AUDIT_round%03d.json' % int(scope['rnd'])),
                   dict(stats, round=int(scope['rnd']), clients=ids, sample_counts=counts,
                        rotation_lr_scale=plan['rbl']['rotation_lr_scale'], aggregation='weighted_B_then_exp'))
        state['rbl_client_heads'] = []

    def teacher_hash(model_state, head_state):
        h = hashlib.sha256()
        for name, mapping in [('model', model_state), ('g_head', head_state)]:
            for key, tensor in sorted(mapping.items()):
                h.update((name + '/' + key + '/' + str(tensor.dtype) + '/' + str(tuple(tensor.shape))).encode())
                h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def client_teacher_hash(auxiliary_state, local_states):
        h = hashlib.sha256()
        groups = [('g_aux', auxiliary_state)] + [('local%d' % i, x) for i, x in enumerate(local_states)]
        for name, mapping in groups:
            for key, tensor in sorted(mapping.items()):
                h.update((name + '/' + key + '/' + str(tensor.dtype) + '/' + str(tuple(tensor.shape))).encode())
                h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def audit_teacher():
        for module in [state['teacher_model'], state['teacher_head'], state['teacher_aux']] + state['teacher_locals']:
            assert not any(child.training for child in module.modules())
            assert all(not p.requires_grad and p.grad is None for p in module.parameters())
        actual = teacher_hash(state['teacher_model'].state_dict(), state['teacher_head'].state_dict())
        assert actual == state['teacher_sha256'], 'Fixed teacher weights or BN changed'
        client_actual = client_teacher_hash(state['teacher_aux'].state_dict(),
                                           [head.state_dict() for head in state['teacher_locals']])
        assert client_actual == state['teacher_client_heads_sha256'], 'Fixed client teacher heads changed'
        return actual

    def bind_teacher(local, client_id):
        assert 0 <= int(client_id) < len(state['teacher_locals'])
        local.teacher_model = state['teacher_model']
        local.teacher_head = state['teacher_head']
        local.teacher_aux = state['teacher_aux']
        local.teacher_local = state['teacher_locals'][int(client_id)]
        local.head_class_ids = list(state['head_class_ids'])
        local.kd_temperature = kd_temperature
        local.kd_weight = kd_lambda
        local.client_kd_temperature = client_kd_temperature
        local.client_kd_weight = client_kd_lambda
        local.teacher_client_id = int(client_id)

    def audit_partition(scope):
        # Upstream enables cuDNN benchmarking before dataset creation. Apply the
        # declared paired runtime after that assignment and before model forwards.
        configure_numerics()
        args = scope['args']
        users, tests = scope['dict_users'], scope['dict_localtest']
        train, test = scope['dataset_train'], scope['dataset_test']
        train_ids = [sorted(int(v) for v in users[i]) for i in range(args.num_users)]
        test_ids = [sorted(int(v) for v in tests[i]) for i in range(args.num_users)]
        train_order = [[int(v) for v in list(users[i])] for i in range(args.num_users)]
        test_order = [[int(v) for v in list(tests[i])] for i in range(args.num_users)]
        flat = [v for ids in train_ids for v in ids]
        assert args.num_classes == {'cifar10': 10, 'cifar100': 100}[args.dataset]
        assert args.IF in (0.01, 0.02) and args.imbtype == 'exp'
        expected_counts = [int((50000 // args.num_classes) * (args.IF ** (i / (args.num_classes - 1)))) for i in range(args.num_classes)]
        assert args.num_users == 10 and len(train) == sum(expected_counts) and len(test) == 10000
        assert len(flat) == len(set(flat)) == len(train)
        assert set(flat) == set(range(len(train)))
        assert min(map(len, train_ids)) > 0 and min(map(len, test_ids)) > 0
        targets = np.asarray(train.targets, dtype=np.int64)
        assert np.bincount(targets, minlength=args.num_classes).tolist() == expected_counts
        train_counts = np.bincount(targets, minlength=args.num_classes).tolist()
        # This gate uses training labels only. The old metric group is recorded
        # separately because upstream defines it from the local-test allocation.
        protection_ids = head_class_ids_from_counts(train_counts)
        from util.util import shot_split
        eval_groups, _ = shot_split(scope['datasetObj'].global_test_distribution, threshold_3shot=[75, 95])
        eval_groups = {k: [int(v) for v in values] for k, values in eval_groups.items()}
        assert protection_ids == [i for i, count in enumerate(expected_counts) if count > 100], 'Unexpected protected classes'
        # Evaluation groups vary with alpha; they must not gate training protection.
        state['head_class_ids'] = protection_ids
        actual_test_counts = [np.bincount(np.asarray(test.targets)[ids], minlength=args.num_classes).tolist() for ids in test_ids]
        identity = {'train_ids': train_ids, 'local_test_ids': test_ids,
                    'train_iteration_order': train_order, 'local_test_iteration_order': test_order,
                    'images_sha256': hashlib.sha256(np.asarray(train.data).tobytes()).hexdigest(),
                    'targets_sha256': hashlib.sha256(targets.tobytes()).hexdigest()}
        partition_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        record = dict(identity, partition_sha256=partition_hash, seed=cli.seed,
                      method=cli.method, train_sizes=list(map(len, train_ids)),
                      local_test_sizes=list(map(len, test_ids)),
                      train_class_counts=train_counts,
                      client_train_class_counts=scope['datasetObj'].training_set_distribution.tolist(),
                      actual_local_test_class_counts=actual_test_counts,
                      dataset=args.dataset, num_classes=args.num_classes,
                      kd_protected_class_ids=protection_ids, kd_protected_class_fraction=len(protection_ids)/args.num_classes,
                      kd_class_rule='original global train count > 100; no test-derived training gate',
                      official_evaluation_groups=eval_groups,
                      source_commit=manifest['commit'])
        write_json(work / 'PARTITION.json', record)
        state['partition'] = record
        if cli.phase != 'data':
            pre = root / 'data_checks' / ('%s_seed%d' % (cli.method, cli.seed)) / 'PARTITION.json'
            assert json.loads(pre.read_text())['partition_sha256'] == partition_hash
        expected = reference / 'data_checks' / ('fedrela_seed%d' % cli.seed) / 'PARTITION.json'
        assert json.loads(expected.read_text())['partition_sha256'] == partition_hash
        if parent is not None:
            assert parent['partition']['partition_sha256'] == partition_hash

    def save_complete(scope, rnd, name='latest.pt'):
        before = capture_rng()
        relabel_files = {p.name: p.read_bytes() for p in (work / 'output/relabels').glob('*.pkl')}
        payload = {'format_version': 1, 'round_completed': rnd, 'next_round': rnd + 1,
                   'source_commit': manifest['commit'], 'plan_sha256': digest(root / 'plan.json'),
                   'args': {k: str(v) if k == 'device' else v for k, v in vars(scope['args']).items()},
                   'model': cpu_state(scope['model']), 'w_glob': cpu_state(scope['w_glob']),
                   'g_head': cpu_state(scope['g_head']), 'g_aux': cpu_state(scope['g_aux']),
                   'l_heads': [cpu_state(x) for x in scope['l_heads']], 'rng': before,
                   'module_training_modes': {'model': scope['model'].training, 'g_head': scope['g_head'].training,
                                             'g_aux': scope['g_aux'].training,
                                             'l_heads': [x.training for x in scope['l_heads']]},
                   'partition': state['partition'], 'relabel_cache': relabel_files,
                   'metrics_history': state['prefix_rows'] + state['rows'],
                   'lineage': lineage,
                   'teacher_model': cpu_state(state['teacher_model']),
                   'teacher_g_head': cpu_state(state['teacher_head']),
                   'teacher_g_aux': cpu_state(state['teacher_aux']),
                   'teacher_l_heads': [cpu_state(head) for head in state['teacher_locals']],
                   'teacher_sha256': state['teacher_sha256'],
                   'teacher_client_heads_sha256': state['teacher_client_heads_sha256'],
                   'kd_protected_class_ids': state['head_class_ids'],
                   'kd_lambda': kd_lambda, 'kd_temperature': kd_temperature,
                   'client_kd_lambda': client_kd_lambda, 'client_kd_temperature': client_kd_temperature,
                   'numerics': numerics_state(), 'rbl': plan['rbl'],
                   'pm_original_labels': True, 'pm_label_policy': 'original_labels',
                   'implementation_sha256': digest(__file__),
                   'implementation_identity': json.loads((root / 'IMPLEMENTATION_MANIFEST.json').read_text())['files'],
                   'optimizer_state': 'Upstream rebuilds SGD for every client/local call; no persistent round-boundary optimizer',
                   'control': {'max_overall': scope.get('max_overall', 0),
                               'overall_peak': scope.get('overall_peak', 0),
                               'last_peak_rnd_after_relabel': scope.get('last_peak_rnd_after_relabel')}}
        path = work / 'checkpoints' / name
        tmp = path.with_suffix('.tmp')
        torch.save(payload, tmp)
        tmp.replace(path)
        model_hash = weights_hash(payload)
        after = capture_rng()
        if rng_hash(before) != rng_hash(after):
            raise RuntimeError('Observation/checkpoint code changed RNG state')
        note = {'round': rnd, 'weights_sha256': model_hash, 'rng_sha256': rng_hash(before),
                'partition_sha256': state['partition']['partition_sha256'],
                'file': name, 'bytes': path.stat().st_size}
        if rnd in plan['checkpoint_rounds']:
            fixed = work / 'checkpoints' / ('round%03d.pt' % rnd)
            shutil.copyfile(path, fixed)
            write_json(work / 'checkpoints' / ('round%03d.json' % rnd), note)
        return note

    def audit_initialized(scope):
        assert numerics_state() == expected_numerics
        assert scope['args'].load == '' and scope['rndstart'] == 0
        assert scope['args'].early_stop_after_relabel_patience == 0
        assert scope['g_head'].bias is not None
        assert len(scope['l_heads']) == 10
        assert parent is not None
        assert weights_hash(parent) == parent_note['weights_sha256']
        assert rng_hash(parent['rng']) == parent_note['rng_sha256']
        args = scope['args']
        args.hard_relabel_enabled = True
        args.pm_original_labels = True
        args.rotation_lr_scale = plan['rbl']['rotation_lr_scale']
        args.hard_refresh_rounds = plan['hard_labels']['refresh_rounds']
        scope['g_head'] = RotatedFixedHead.from_linear(scope['g_head'])
        state['rbl_client_heads'] = []
        for name in ['model', 'g_head', 'g_aux']:
            scope[name].load_state_dict(parent[name], strict=True)
            scope[name].train(parent['module_training_modes'][name])
        for i, head in enumerate(scope['l_heads']):
            head.load_state_dict(parent['l_heads'][i], strict=True)
            head.train(parent['module_training_modes']['l_heads'][i])
        # Official FedAvg also averages integer BN counters into float buffers;
        # model.load_state_dict casts them back to the module's int64 dtype.
        # Preserve BOTH saved representations; do not silently rewrite w_glob.
        assert set(parent['model']) == set(parent['w_glob'])
        converted_counters = []
        for key, model_value in parent['model'].items():
            aggregate_value = parent['w_glob'][key]
            assert model_value.shape == aggregate_value.shape
            if model_value.dtype != aggregate_value.dtype:
                assert key.endswith('.num_batches_tracked') and model_value.dtype == torch.int64 and aggregate_value.dtype == torch.float32
                assert torch.isfinite(aggregate_value).all().item() and (aggregate_value >= 0).all().item()
                converted_counters.append({'key': key, 'model_value': model_value.item(), 'aggregate_value': aggregate_value.item()})
            assert torch.equal(model_value, aggregate_value.to(dtype=model_value.dtype)), key
        for group in [parent['model'], parent['g_head'], parent['g_aux']] + parent['l_heads']:
            assert all(torch.isfinite(v).all().item() for v in group.values())
        scope['w_glob'] = copy.deepcopy(parent['w_glob'])
        scope['w_locals'] = [copy.deepcopy(scope['w_glob']) for _ in range(10)]
        scope['rndstart'] = parent['next_round']
        scope.update(parent['control'])
        for var, metric in [('overallacc', 'global_acc'), ('manyacc', 'global_head'),
                            ('mediumacc', 'global_middle'), ('fewacc', 'global_tail')]:
            scope[var] = [r[metric] for r in parent['metrics_history']]
        state['prefix_rows'] = copy.deepcopy(parent['metrics_history'])
        for key, source_name in [('teacher_model', 'model'), ('teacher_head', 'g_head'), ('teacher_aux', 'g_aux')]:
            state[key] = copy.deepcopy(scope[source_name]).eval()
            for parameter in state[key].parameters():
                parameter.requires_grad_(False)
                parameter.grad = None
        state['teacher_locals'] = [copy.deepcopy(head).eval() for head in scope['l_heads']]
        for head in state['teacher_locals']:
            for parameter in head.parameters():
                parameter.requires_grad_(False)
                parameter.grad = None
        state['teacher_sha256'] = teacher_hash(parent['model'], parent['g_head'])
        state['teacher_client_heads_sha256'] = client_teacher_hash(parent['g_aux'], parent['l_heads'])
        audit_teacher()
        restore_rng(parent['rng'])
        note = save_complete(scope, 179, 'initial.pt')
        assert note['weights_sha256'] == parent_note['weights_sha256']
        assert note['rng_sha256'] == parent_note['rng_sha256']
        note.update(source_commit=manifest['commit'], seed=cli.seed, method=cli.method,
                    torch=torch.__version__, cuda=torch.version.cuda,
                    device=torch.cuda.get_device_name(0),
                    ssec_mean_norm=float(scope['g_head'].weight.detach().norm(dim=1).mean()))
        note.update(lineage=lineage, exact_parent_weights_and_rng=True,
                    teacher_sha256=state['teacher_sha256'],
                    teacher_client_heads_sha256=state['teacher_client_heads_sha256'],
                    kd_lambda=kd_lambda, kd_temperature=kd_temperature,
                    client_kd_lambda=client_kd_lambda, client_kd_temperature=client_kd_temperature,
                    numerics=numerics_state(),
                    pm_original_labels=True, pm_label_policy='original_labels',
                    kd_protected_class_ids=state['head_class_ids'],
                    official_evaluation_head_ids=state['partition']['official_evaluation_groups']['head'],
                    preserved_official_bn_counter_casts=converted_counters,
                    implementation_identity=json.loads((root / 'IMPLEMENTATION_MANIFEST.json').read_text())['files'])
        write_json(work / 'INITIAL.json', note)

    def audit_client(scope):
        local = scope['local']
        client_head = scope['client_rbl_head']
        rbl_stats = audit_rbl_head(client_head)
        state['rbl_client_heads'].append((int(scope['client_id']), copy.deepcopy(client_head).cpu()))
        write_json(work / 'audit' / ('RBL_client_round%03d_client%d.json' % (scope['rnd'], scope['client_id'])), rbl_stats)
        hard_stats, kd_stats = local.hard_label_stats, local.head_kd_stats
        assert hard_stats is not None and kd_stats is not None
        expected_count = sum(state['partition']['client_train_class_counts'][int(scope['client_id'])][i]
                             for i in state['head_class_ids']) * scope['args'].local_ep
        assert kd_stats['head_sample_count'] == expected_count
        assert kd_stats['sample_count'] == len(scope['dict_users'][scope['client_id']]) * scope['args'].local_ep
        if kd_lambda:
            for key in ['teacher_parameter_versions_unchanged', 'teacher_buffers_unchanged',
                        'teacher_gradients_absent', 'teacher_eval_and_frozen']:
                assert kd_stats[key] is True
            assert (kd_stats['teacher_forward_batches'] > 0) == (expected_count > 0)
        else:
            assert kd_stats['teacher_forward_batches'] == 0 and kd_stats['kd_weighted'] == 0
        assert all(math.isfinite(kd_stats[key]) for key in
                   ['ce_backbone', 'kd_raw', 'kd_tscaled', 'kd_weighted', 'backbone_objective_batch_mean'])
        client_stats = local.client_kd_stats
        assert client_stats['head_sample_count'] == expected_count
        assert client_stats['sample_count'] == kd_stats['sample_count']
        assert kd_stats['weight'] == kd_lambda and client_stats['weight'] == client_kd_lambda
        assert client_stats['pm_original_labels'] is True
        assert client_stats['pm_label_policy'] == 'original_labels'
        assert client_stats['pm_vs_original_sample_count'] == 0
        assert client_stats['pm_vs_hard_sample_count'] == client_stats['original_vs_hard_sample_count']
        assert local.teacher_client_id == int(scope['client_id'])
        assert local.teacher_local is state['teacher_locals'][int(scope['client_id'])]
        if client_kd_lambda:
            for key in ['teacher_parameter_versions_unchanged', 'teacher_buffers_unchanged',
                        'teacher_gradients_absent', 'teacher_eval_and_frozen']:
                assert client_stats[key] is True
            assert (client_stats['teacher_forward_batches'] > 0) == (expected_count > 0)
        else:
            assert client_stats['teacher_forward_batches'] == 0 and client_stats['kd_weighted'] == 0
        assert all(math.isfinite(client_stats[key]) for key in
                   ['ce_auxiliary', 'ce_private', 'ce_heads', 'kd_raw', 'kd_tscaled', 'kd_weighted', 'heads_objective_batch_mean'])
        state['client_rows'].append({'round': int(scope['rnd']), 'client': int(scope['client_id']),
                                     'loss': float(scope['loss_local']),
                                     'relabeled': int(scope['_relabel_fflag']),
                                     'hard_labels': hard_stats, 'head_kd': kd_stats, 'client_kd': client_stats})

    def audit_round(scope):
        source_check(root)
        assert numerics_state() == expected_numerics
        rnd = int(scope['rnd'])
        assert len(scope['acc_list']) == 10
        clients = [r for r in state['client_rows'] if r['round'] == rnd]
        assert len(clients) == 10 and len({r['client'] for r in clients}) == 10
        row = {'round': rnd, 'global_acc': float(scope['acc_s2']),
               'global_head': float(scope['global_3shot_acc']['head']),
               'global_middle': float(scope['global_3shot_acc']['middle']),
               'global_tail': float(scope['global_3shot_acc']['tail']),
               'local_acc': float(np.mean(scope['acc_list'])),
               'local_macro_f1': float(np.mean(scope['f1_macro_list'])),
               'local_weighted_f1': float(np.mean(scope['f1_weighted_list'])),
               'loss': float(scope['avg_local_loss']),
               'relabel_num': sum(r['relabeled'] for r in clients),
               'pm_original_vs_hard_exposures': sum(r['client_kd']['original_vs_hard_sample_count'] for r in clients),
               'pm_vs_original_exposures': sum(r['client_kd']['pm_vs_original_sample_count'] for r in clients),
               'lr': scope['args'].lr * (0.1 if rnd >= scope['args'].relabel_start else 1),
               'elapsed_seconds': time.monotonic() - state['started'],
               'round_seconds': time.monotonic() - state['last_round_time']}
        for key, value in row.items():
            assert math.isfinite(value), (key, value)
        for key in ['global_acc', 'global_head', 'global_middle', 'global_tail', 'local_acc', 'local_macro_f1', 'local_weighted_f1']:
            assert 0 <= row[key] <= 1, (key, row[key])
        if rnd < scope['args'].relabel_start:
            assert row['relabel_num'] == 0
        else:
            caches = sorted((work / 'output/relabels').glob('*.pkl'))
            assert len(caches) == 10, 'Expected one persistent relabel cache per client'
            hashes = {p.name: digest(p) for p in caches}
            cached_count = sum(len(pickle.loads(p.read_bytes())['relabel_flag']) for p in caches)
            assert row['relabel_num'] == cached_count
            infos = [pickle.loads(p.read_bytes()) for p in caches]
            refreshing = refresh_required(rnd, refresh_start, refresh_rounds)
            expected_cache_round = expected_refresh_round(rnd, refresh_start, refresh_rounds)
            assert all(info['refresh_round'] == expected_cache_round for info in infos)
            if not refreshing:
                assert hashes == state['relabel_hashes'], 'Frozen one-shot hard cache changed'
            for info in infos:
                validate_hard_cache(info, client_id=info['client_id'], refresh_round=expected_cache_round, class_num=scope['args'].num_classes)
            state['relabel_hashes'] = hashes
            write_json(work / ('RELABEL_AUDIT_round%03d.json' % rnd),
                       {'round': rnd, 'refreshed': refreshing, 'count': cached_count,
                        'files_sha256': hashes, 'stats': [i['hard_stats'] for i in infos]})
        teacher_sha = audit_teacher()
        audit_rbl_head(scope['g_head'])
        write_json(work / ('TEACHER_AUDIT_round%03d.json' % rnd),
                   {'round': rnd, 'teacher_sha256': teacher_sha, 'unchanged': True,
                    'teacher_client_heads_sha256': state['teacher_client_heads_sha256'],
                    'kd_lambda': kd_lambda, 'kd_temperature': kd_temperature,
                    'client_kd_lambda': client_kd_lambda, 'client_kd_temperature': client_kd_temperature,
                    'protected_class_ids': state['head_class_ids'],
                    'client_statistics': [r['head_kd'] for r in clients],
                    'client_predictor_statistics': [r['client_kd'] for r in clients]})
        with (work / 'audit/metrics.csv').open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if not state['rows']:
                writer.writeheader()
            writer.writerow(row)
        with (work / 'audit/clients.jsonl').open('a') as f:
            f.write(json.dumps({'round': rnd, 'training': clients,
                               'local_accuracy': list(map(float, scope['acc_list'])),
                               'local_macro_f1': list(map(float, scope['f1_macro_list'])),
                               'local_weighted_f1': list(map(float, scope['f1_weighted_list']))}) + '\n')
        state['rows'].append(row)
        save_complete(scope, rnd)
        write_json(work / 'PROGRESS.json', dict(row, time=utc(), pid=os.getpid(),
                   completed_rounds=rnd + 1, status='training', method=cli.method, seed=cli.seed))
        state['client_rows'] = []
        state['last_round_time'] = time.monotonic()

    path = source / 'fedloge_100.py'
    tree = ast.parse(path.read_bytes(), filename=str(path))
    if parent is not None:
        class ReuseSSEC(ast.NodeTransformer):
            def visit_Call(self, node):
                node = self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and node.func.attr == 'gen_sparse_ETF':
                    return ast.copy_location(ast.Call(func=ast.Name(id='parent_ssec', ctx=ast.Load()), args=[], keywords=[]), node)
                return node
        tree = ReuseSSEC().visit(tree)
    main_if = next(n for n in tree.body if isinstance(n, ast.If)
                   and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name)
                   and n.test.left.id == '__name__')
    model_index = next(i for i, n in enumerate(main_if.body) if isinstance(n, ast.Assign)
                       and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                       and n.value.func.id == 'build_model')
    partition_hook = ast.parse('audit_partition(globals())').body[0]
    main_if.body.insert(model_index, partition_hook)
    if cli.phase == 'data':
        main_if.body = main_if.body[:model_index + 1]
    else:
        loop_index = next(i for i, n in enumerate(main_if.body) if isinstance(n, ast.For)
                          and isinstance(n.target, ast.Name) and n.target.id == 'rnd')
        loop = main_if.body[loop_index]
        main_if.body.insert(loop_index, ast.parse('audit_initialized(globals())').body[0])
        client_loop = next(n for n in loop.body if isinstance(n, ast.For)
                           and isinstance(n.target, ast.Name) and n.target.id == 'client_id')
        local_index = next(i for i, n in enumerate(client_loop.body)
                           if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'local' for t in n.targets))
        client_loop.body.insert(local_index + 1, ast.parse('bind_teacher(local, client_id)').body[0])
        update_stmt = next(n for n in client_loop.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'update_weights_gaux')
        head_kw = next(k for k in update_stmt.value.keywords if k.arg == 'g_head')
        head_kw.value = ast.Name(id='client_rbl_head', ctx=ast.Load())
        client_loop.body.insert(client_loop.body.index(update_stmt), ast.parse('client_rbl_head = copy.deepcopy(g_head).to(args.device)').body[0])
        client_loop.body.append(ast.parse('audit_client(globals())').body[0])
        loop.body.insert(loop.body.index(client_loop) + 1, ast.parse('aggregate_rbl(globals())').body[0])
        loop.body.append(ast.parse('audit_round(globals())').body[0])
    ast.fix_missing_locations(tree)
    instrumented = ast.unparse(tree)
    (work / 'audit/instrumented_entry.py').write_text(instrumented, encoding='utf8')
    scope = {'__name__': '__main__', '__file__': str(path), 'audit_partition': audit_partition,
             'audit_initialized': audit_initialized, 'audit_client': audit_client, 'audit_round': audit_round,
             'bind_teacher': bind_teacher, 'aggregate_rbl': aggregate_rbl,
             'parent_ssec': lambda: parent['g_head']['base_weight'].t().clone()}
    exec(compile(tree, str(path), 'exec'), scope)

    if cli.phase == 'data':
        write_json(work / 'PASSED.json', {'time': utc(), 'partition_sha256': state['partition']['partition_sha256']})
        print(json.dumps({'phase': 'data', 'method': cli.method, 'seed': cli.seed,
                          'train_sizes': state['partition']['train_sizes'], 'passed': True}))
        return

    assert [r['round'] for r in state['rows']] == list(range(180, plan['parameters']['rounds']))
    row = state['rows'][-1]
    result = {'method': cli.method, 'seed': cli.seed, 'round': row['round'], 'completed_at': utc(),
              'source_commit': manifest['commit'], 'partition_sha256': state['partition']['partition_sha256'],
              'global_raw': {'overall': row['global_acc'], 'head': row['global_head'],
                             'middle': row['global_middle'], 'tail': row['global_tail']},
              'local': {'accuracy': row['local_acc'], 'macro_f1': row['local_macro_f1'],
                        'weighted_f1': row['local_weighted_f1']},
              'relabel_num': row['relabel_num'], 'elapsed_seconds': row['elapsed_seconds'],
              'lineage': lineage, 'new_training_rounds': len(state['rows']),
              'hard_refresh_rounds': refresh_indices,
              'pm_original_labels': True, 'pm_label_policy': 'original_labels',
              'kd_lambda': kd_lambda, 'kd_temperature': kd_temperature,
              'client_kd_lambda': client_kd_lambda, 'client_kd_temperature': client_kd_temperature,
              'numerics': numerics_state(), 'rbl': plan['rbl'],
              'teacher_client_heads_sha256': state['teacher_client_heads_sha256'],
              'teacher_sha256': audit_teacher(), 'kd_protected_class_ids': state['head_class_ids'],
              'experimental_status': 'reproduction run'}
    write_json(work / 'FINAL.json', result)
    write_json(work / 'PROGRESS.json', dict(result, status='completed', completed_rounds=plan['parameters']['rounds']))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
