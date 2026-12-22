"""Train SSE-C rotation from code round0 through179, before hard labels or KD."""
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


PREFIX_ROUNDS = 180
PREFIX_NUMERICS = {'cudnn_benchmark': False, 'cudnn_deterministic': True,
                   'deterministic_algorithms': True, 'cublas_workspace_config': ':4096:8'}
ROTATION_LR_SCALE = 0.1


def validate_prefix_plan(plan, root, method, seed):
    """Keep scientific rounds=200 while limiting only this execution to 180."""
    alpha = float(plan['parameters']['alpha_dirichlet'])
    assert alpha in (0.1, 0.3, 10.0)
    assert plan['protocol_status'] == 'ready' and plan['seeds'] == [seed]
    assert method == 'fedrela' and seed in (1, 2, 3)
    assert plan['parameters']['dataset'] in ('cifar10', 'cifar100')
    assert plan['parameters']['IF'] in (0.01, 0.02) and plan['parameters']['imbtype'] == 'exp'
    assert plan['parameters']['rounds'] == 200 and plan['relabel_start']['fedrela'] == PREFIX_ROUNDS
    assert plan['prefix_rounds'] == PREFIX_ROUNDS and plan['numerics'] == PREFIX_NUMERICS
    assert plan['rbl']['rotation_lr_scale'] == ROTATION_LR_SCALE
    assert plan['rbl'].get('start_round') == 0, 'RBL must start at the first communication round'
    assert plan['parameters'].get('load', '') == '', 'Prefixes must start fresh, never from another alpha checkpoint'
    assert plan['parameters'].get('early_stop_after_relabel_patience', 0) == 0
    return alpha


def instrument_entry(source_bytes, phase, filename='<upstream>'):
    """Pure AST transform, separately tested without importing model libraries."""
    assert phase in ('data', 'train')
    tree = ast.parse(source_bytes, filename=filename)
    entries = [n for n in tree.body if isinstance(n, ast.If)
               and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name)
               and n.test.left.id == '__name__']
    assert len(entries) == 1, 'Expected one upstream main entry'
    main_if = entries[0]
    benchmark_assignments = [node for node in main_if.body if isinstance(node, ast.Assign)
                             and any(ast.unparse(target) == 'torch.backends.cudnn.benchmark' for target in node.targets)]
    assert len(benchmark_assignments) == 1, 'Expected the upstream numerical setting'
    benchmark_assignments[0].value = ast.Constant(value=False)
    model_indices = [i for i, n in enumerate(main_if.body) if isinstance(n, ast.Assign)
                     and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                     and n.value.func.id == 'build_model']
    assert len(model_indices) == 1, 'Expected one model construction'
    model_index = model_indices[0]
    main_if.body.insert(model_index, ast.parse('audit_partition(globals())').body[0])
    if phase == 'data':
        main_if.body = main_if.body[:model_index + 1]
    else:
        loops = [(i, n) for i, n in enumerate(main_if.body) if isinstance(n, ast.For)
                 and isinstance(n.target, ast.Name) and n.target.id == 'rnd']
        assert len(loops) == 1, 'Expected one communication loop'
        loop_index, loop = loops[0]
        expected = ast.parse('tqdm(range(rndstart, args.rounds))', mode='eval').body
        assert ast.dump(loop.iter, include_attributes=False) == ast.dump(expected, include_attributes=False), 'Unexpected loop bounds'
        main_if.body.insert(loop_index, ast.parse('audit_initialized(globals())').body[0])
        # Do not mutate args.rounds: checkpoint consumers require the original
        # 200-round scientific protocol, including its unchanged schedules.
        loop.iter = ast.parse('tqdm(range(rndstart, 180))', mode='eval').body
        client_loops = [n for n in loop.body if isinstance(n, ast.For)
                        and isinstance(n.target, ast.Name) and n.target.id == 'client_id']
        assert len(client_loops) == 1, 'Expected one local-client loop'
        client_loop = client_loops[0]
        updates = [node for node in client_loop.body if isinstance(node, ast.Assign)
                   and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                   and node.value.func.attr == 'update_weights_gaux']
        assert len(updates) == 1, 'Expected one local update call'
        update = updates[0]
        head_args = [keyword for keyword in update.value.keywords if keyword.arg == 'g_head']
        assert len(head_args) == 1, 'Expected one explicit global-head argument'
        expected_head = ast.parse('copy.deepcopy(g_head).to(args.device)', mode='eval').body
        assert ast.dump(head_args[0].value, include_attributes=False) == ast.dump(expected_head, include_attributes=False)
        head_args[0].value = ast.Name(id='client_rbl_head', ctx=ast.Load())
        client_loop.body.insert(client_loop.body.index(update), ast.parse('client_rbl_head = copy.deepcopy(g_head).to(args.device)').body[0])
        client_loop.body.append(ast.parse('audit_client(globals())').body[0])
        loop.body.insert(loop.body.index(client_loop) + 1, ast.parse('aggregate_rbl(globals())').body[0])
        loop.body.append(ast.parse('audit_round(globals())').body[0])
        # No upstream post-loop work may begin an unintended continuation.
        # The runner closes loggers explicitly after this entry returns.
        main_if.body = main_if.body[:loop_index + 2]
    ast.fix_missing_locations(tree)
    return tree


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
    implementation_path = root / 'IMPLEMENTATION_MANIFEST.json'
    if implementation_path.exists():
        implementation = json.loads(implementation_path.read_text())
        for name, expected in implementation['files'].items():
            if digest(root / name) != expected:
                raise RuntimeError('Prefix implementation changed: ' + name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--method', choices=['fedrela'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--phase', choices=['data', 'train'], required=True)
    cli = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions must remain enabled for protocol validation.')
    root = cli.root.resolve()
    plan = json.loads((root / 'plan.json').read_text(encoding='utf-8-sig'))
    alpha = validate_prefix_plan(plan, root, cli.method, cli.seed)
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
    helper_directory = root if (root / 'rbl.py').exists() else root.parent
    sys.path.insert(0, str(helper_directory))
    os.environ['MPLBACKEND'] = 'Agg'
    assert 'torch' not in sys.modules, 'Prefix numerical environment must be set before Torch imports'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import numpy as np
    import torch

    from rbl import RotatedFixedHead, aggregate_rotated_heads, assert_fixed_components
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    def numerics_state():
        return {'cudnn_benchmark': torch.backends.cudnn.benchmark,
                'cudnn_deterministic': torch.backends.cudnn.deterministic,
                'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}

    assert numerics_state() == PREFIX_NUMERICS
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
               'plan_sha256': digest(root / 'plan.json'), 'pid': os.getpid(),
               'prefix_rounds': PREFIX_ROUNDS, 'alpha_dirichlet': alpha, 'numerics': numerics_state(),
               'initialization': 'fresh upstream model and SSE-C; identity rotation before round0',
               'rbl_enabled': True, 'rbl_from_round': 0, 'rotation_lr_scale': ROTATION_LR_SCALE})
    state = {'started': time.monotonic(), 'last_round_time': time.monotonic(), 'client_rows': [],
             'partition': None, 'rows': [], 'raw_states': [], 'rbl_client_heads': []}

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
        assert_fixed_components(head, state['rbl_base_weight'].to(head.base_weight.device),
                                state['rbl_bias'].to(head.bias.device))
        assert torch.isfinite(head.B).all().item()
        with torch.no_grad():
            rotation = head.rotation()
            identity = torch.eye(rotation.shape[0], dtype=rotation.dtype, device=rotation.device)
            effective = head.base_weight @ rotation
            orthogonality = float((rotation.T @ rotation - identity).abs().max().item())
            gram = float((effective @ effective.T - head.base_weight @ head.base_weight.T).abs().max().item())
            row_norm = float((effective.norm(dim=1) - head.base_weight.norm(dim=1)).abs().max().item())
        assert orthogonality < 2e-4 and gram < 2e-5, (orthogonality, gram)
        return {'orthogonality_max_abs': orthogonality, 'gram_max_abs': gram,
                'row_norm_max_abs': row_norm, 'B_norm': float(head.B.detach().norm().item()),
                'base_and_bias_unchanged': True, 'rbl_from_round': 0}

    def checked_aggregate(heads, counts, device):
        # Match the production helper's original-sample-weighted B aggregation;
        # check against an independent stacked weighted sum, never averaged R/W.
        result = aggregate_rotated_heads(heads, counts).to(device)
        expected = torch.stack([head.B.detach().cpu() * (count / sum(counts))
                                for head, count in zip(heads, counts)], dim=0).sum(dim=0)
        assert torch.allclose(result.B.detach().cpu(), expected, rtol=1e-5, atol=1e-7)
        return result, audit_rbl_head(result)

    def aggregate_rbl(scope):
        heads = state['rbl_client_heads']
        ids = [int(value) for value in scope['idxs_users']]
        assert len(heads) == len(ids) == 10 and [client for client, _ in heads] == ids
        counts = [len(scope['dict_users'][client]) for client in ids]
        scope['g_head'], stats = checked_aggregate([head for _, head in heads], counts, scope['args'].device)
        if int(scope['rnd']) == 0:
            assert stats['B_norm'] > 0, 'RBL did not learn in the first communication round'
        state['last_rbl_audit'] = dict(stats, round=int(scope['rnd']), clients=ids, sample_counts=counts,
                                     rotation_lr_scale=ROTATION_LR_SCALE, aggregation='weighted_B_then_exp')
        write_json(work / ('RBL_AUDIT_round%03d.json' % int(scope['rnd'])), state['last_rbl_audit'])
        state['rbl_client_heads'] = []

    def audit_partition(scope):
        args = scope['args']
        assert args.load == '' and args.rounds == 200 and args.relabel_start == PREFIX_ROUNDS
        assert float(args.alpha_dirichlet) == alpha and args.seed == cli.seed
        assert numerics_state() == PREFIX_NUMERICS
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
        actual_test_counts = [np.bincount(np.asarray(test.targets)[ids], minlength=args.num_classes).tolist() for ids in test_ids]
        identity = {'train_ids': train_ids, 'local_test_ids': test_ids,
                    'train_iteration_order': train_order, 'local_test_iteration_order': test_order,
                    'images_sha256': hashlib.sha256(np.asarray(train.data).tobytes()).hexdigest(),
                    'targets_sha256': hashlib.sha256(targets.tobytes()).hexdigest()}
        partition_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        record = dict(identity, partition_sha256=partition_hash, seed=cli.seed,
                      method=cli.method, train_sizes=list(map(len, train_ids)),
                      local_test_sizes=list(map(len, test_ids)),
                      train_class_counts=np.bincount(targets, minlength=args.num_classes).tolist(),
                      client_train_class_counts=scope['datasetObj'].training_set_distribution.tolist(),
                      actual_local_test_class_counts=actual_test_counts,
                      source_commit=manifest['commit'], alpha_dirichlet=alpha, dataset=args.dataset, num_classes=args.num_classes)
        write_json(work / 'PARTITION.json', record)
        state['partition'] = record
        if cli.phase != 'data':
            pre = root / 'data_checks' / ('%s_seed%d' % (cli.method, cli.seed)) / 'PARTITION.json'
            assert json.loads(pre.read_text())['partition_sha256'] == partition_hash

    def save_complete(scope, rnd, name='latest.pt'):
        assert -1 <= rnd < PREFIX_ROUNDS
        assert [row['round'] for row in state['rows']] == list(range(rnd + 1))
        assert scope['args'].rounds == 200 and scope['args'].relabel_start == PREFIX_ROUNDS
        assert scope['args'].id == 'fedrela_seed%d_' % cli.seed and scope['args'].load == ''
        assert numerics_state() == PREFIX_NUMERICS
        before = capture_rng()
        relabel_files = {p.name: p.read_bytes() for p in (work / 'output/relabels').glob('*.pkl')}
        assert not relabel_files, 'A fresh prefix must never contain relabel caches'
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
                   'metrics_history': state['rows'],
                   'prefix_rounds': PREFIX_ROUNDS, 'numerics': numerics_state(),
                   'initialization': 'fresh upstream model and SSE-C; identity rotation before round0',
                   'rbl_enabled': True, 'rbl_from_round': 0, 'rotation_lr_scale': ROTATION_LR_SCALE,
                   'rbl_last_audit': state.get('last_rbl_audit'),
                   'implementation_sha256': digest(__file__),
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
        if rnd == PREFIX_ROUNDS - 1 or rnd in plan['checkpoint_rounds']:
            fixed = work / 'checkpoints' / ('round%03d.pt' % rnd)
            shutil.copyfile(path, fixed)
            write_json(work / 'checkpoints' / ('round%03d.json' % rnd), note)
        return note

    def audit_initialized(scope):
        assert scope['args'].load == '' and scope['rndstart'] == 0
        assert scope['args'].early_stop_after_relabel_patience == 0
        assert scope['g_head'].bias is not None
        assert len(scope['l_heads']) == 10
        assert scope['args'].rounds == 200 and scope['args'].relabel_start == PREFIX_ROUNDS
        assert not getattr(scope['args'], 'pm_original_labels', False)
        assert numerics_state() == PREFIX_NUMERICS
        assert isinstance(scope['g_head'], torch.nn.Linear), 'SSE-C must first be constructed by the unchanged upstream formula'
        state['rbl_base_weight'] = scope['g_head'].weight.detach().cpu().clone()
        state['rbl_bias'] = scope['g_head'].bias.detach().cpu().clone()
        before = capture_rng()
        scope['g_head'] = RotatedFixedHead.from_linear(scope['g_head'])
        assert rng_hash(capture_rng()) == rng_hash(before), 'Identity rotation initialization consumed RNG'
        assert torch.count_nonzero(scope['g_head'].B).item() == 0
        assert torch.equal(scope['g_head'].weight.detach().cpu(), state['rbl_base_weight'])
        scope['args'].rotation_lr_scale = ROTATION_LR_SCALE
        state['last_rbl_audit'] = dict(audit_rbl_head(scope['g_head']), round=-1,
                                     rotation_lr_scale=ROTATION_LR_SCALE, aggregation='not_started')
        note = save_complete(scope, -1, 'initial.pt')
        note.update(source_commit=manifest['commit'], seed=cli.seed, method=cli.method,
                    torch=torch.__version__, cuda=torch.version.cuda,
                    device=torch.cuda.get_device_name(0),
                    ssec_mean_norm=float(scope['g_head'].weight.detach().norm(dim=1).mean()),
                    alpha_dirichlet=alpha, numerics=numerics_state(), prefix_rounds=PREFIX_ROUNDS,
                    initialization='fresh upstream model and SSE-C; identity rotation before round0',
                    rbl_enabled=True, rbl_from_round=0, rotation_lr_scale=ROTATION_LR_SCALE,
                    rbl=state['last_rbl_audit'])
        write_json(work / 'INITIAL.json', note)

    def audit_client(scope):
        assert 0 <= int(scope['rnd']) < PREFIX_ROUNDS and int(scope['_relabel_fflag']) == 0
        head = scope['client_rbl_head']
        rbl = audit_rbl_head(head)
        state['rbl_client_heads'].append((int(scope['client_id']), copy.deepcopy(head).cpu()))
        state['client_rows'].append({'round': int(scope['rnd']), 'client': int(scope['client_id']),
                                     'loss': float(scope['loss_local']),
                                     'relabeled': int(scope['_relabel_fflag']), 'rbl': rbl})

    def audit_round(scope):
        source_check(root)
        rnd = int(scope['rnd'])
        assert rnd == len(state['rows']) and 0 <= rnd < PREFIX_ROUNDS
        assert numerics_state() == PREFIX_NUMERICS
        assert not state['rbl_client_heads'], 'RBL aggregation must finish before global evaluation'
        assert state['last_rbl_audit']['round'] == rnd
        audit_rbl_head(scope['g_head'])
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
               'lr': scope['args'].lr * (0.1 if rnd >= scope['args'].relabel_start else 1),
               'elapsed_seconds': time.monotonic() - state['started'],
               'round_seconds': time.monotonic() - state['last_round_time']}
        for key, value in row.items():
            assert math.isfinite(value), (key, value)
        for key in ['global_acc', 'global_head', 'global_middle', 'global_tail', 'local_acc', 'local_macro_f1', 'local_weighted_f1']:
            assert 0 <= row[key] <= 1, (key, row[key])
        assert rnd < scope['args'].relabel_start and row['relabel_num'] == 0
        assert not list((work / 'output/relabels').glob('*.pkl')), 'Unexpected relabel cache in prefix'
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
    tree = instrument_entry(path.read_bytes(), cli.phase, filename=str(path))
    instrumented = ast.unparse(tree)
    (work / 'audit/instrumented_entry.py').write_text(instrumented, encoding='utf8')
    scope = {'__name__': '__main__', '__file__': str(path), 'audit_partition': audit_partition,
             'audit_initialized': audit_initialized, 'audit_client': audit_client, 'audit_round': audit_round,
             'aggregate_rbl': aggregate_rbl}
    exec(compile(tree, str(path), 'exec'), scope)
    for name in ('logger', 'realign_logger'):
        if scope.get(name) is not None:
            scope[name].close()

    if cli.phase == 'data':
        write_json(work / 'PASSED.json', {'time': utc(), 'partition_sha256': state['partition']['partition_sha256'],
                   'alpha_dirichlet': alpha, 'numerics': numerics_state()})
        print(json.dumps({'phase': 'data', 'method': cli.method, 'seed': cli.seed,
                          'train_sizes': state['partition']['train_sizes'], 'passed': True}))
        return

    assert [r['round'] for r in state['rows']] == list(range(PREFIX_ROUNDS))
    assert all(r['relabel_num'] == 0 for r in state['rows'])
    assert not list((work / 'output/relabels').glob('*.pkl'))
    checkpoint = work / 'checkpoints/round179.pt'
    checkpoint_note = json.loads(checkpoint.with_suffix('.json').read_text())
    assert checkpoint_note['round'] == PREFIX_ROUNDS - 1
    assert checkpoint_note['bytes'] == checkpoint.stat().st_size
    assert checkpoint_note['partition_sha256'] == state['partition']['partition_sha256']
    row = state['rows'][-1]
    result = {'method': cli.method, 'seed': cli.seed, 'round': row['round'], 'completed_at': utc(),
              'source_commit': manifest['commit'], 'partition_sha256': state['partition']['partition_sha256'],
              'global_raw': {'overall': row['global_acc'], 'head': row['global_head'],
                             'middle': row['global_middle'], 'tail': row['global_tail']},
              'local': {'accuracy': row['local_acc'], 'macro_f1': row['local_macro_f1'],
                        'weighted_f1': row['local_weighted_f1']},
              'relabel_num': row['relabel_num'], 'elapsed_seconds': row['elapsed_seconds'],
              'status': 'prefix_complete', 'completed_rounds': PREFIX_ROUNDS, 'next_round': PREFIX_ROUNDS,
              'prefix_rounds': PREFIX_ROUNDS, 'metrics_history_length': len(state['rows']),
              'alpha_dirichlet': alpha, 'numerics': numerics_state(),
              'initialization': 'fresh upstream model and SSE-C; identity rotation before round0',
              'rbl_enabled': True, 'rbl_from_round': 0, 'rbl_started_from_round0': True,
              'rotation_lr_scale': ROTATION_LR_SCALE,
              'rbl': state['last_rbl_audit'],
              'checkpoint_path': str(checkpoint), 'checkpoint_sha256': digest(checkpoint),
              'checkpoint_note_sha256': digest(checkpoint.with_suffix('.json')),
              'plan_sha256': digest(root / 'plan.json'), 'runner_sha256': digest(__file__),
              'relabel_cache_empty': True, 'formal_prefix_excludes_round180': True}
    write_json(work / 'FINAL.json', result)
    write_json(work / 'PREFIX_FINAL.json', result)
    write_json(work / 'PROGRESS.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
