"""Run the matched FedReLa + FedLoGe control on a prepared experiment root.

Run the data phase before train, using the same root and seed. Each phase
claims its own output directory. The upstream client update and evaluation
are unchanged. The control keeps the fixed SSE-C classifier for 200 rounds.
"""

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(path)


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def source_check(root):
    """Verify both the upstream payload and the executable copied for this run."""
    manifest = json.loads((root / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8-sig'))
    implementation = json.loads((root / 'IMPLEMENTATION_MANIFEST.json').read_text(encoding='utf-8-sig'))
    if 'fedloge_100.py' not in manifest['files']:
        raise ValueError('Missing the upstream training entry in the source manifest')
    for directory, record in [(root / 'upstream', manifest), (root, implementation)]:
        for name, expected in record['files'].items():
            if digest(directory / name) != expected:
                raise RuntimeError('Experiment source changed: ' + name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--method', choices=['fedrela'], default='fedrela')
    parser.add_argument('--seed', type=int, choices=[1, 2, 3], required=True)
    parser.add_argument('--phase', choices=['data', 'train'], required=True)
    cli = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without Python optimization so the protocol checks remain enabled.')
    root = cli.root.expanduser().resolve(strict=True)
    plan = json.loads((root / 'plan.json').read_text(encoding='utf-8-sig'))
    assert plan.get('protocol_status', 'ready') == 'ready'
    assert plan.get('methods', [cli.method]) == [cli.method]
    assert cli.seed in plan.get('seeds', [cli.seed])
    plan.setdefault('relabel_start', {'fedrela': 180})
    assert plan['relabel_start'] == {'fedrela': 180}
    assert plan['checkpoint_rounds'] == [179, 199]
    p = plan['parameters']
    p.setdefault('num_classes', {'cifar10': 10, 'cifar100': 100}[p['dataset']])
    assert p['dataset'] in ('cifar10', 'cifar100') and p['num_classes'] == int(p['dataset'][5:])
    assert p['IF'] in (0.01, 0.02) and p['imbtype'] == 'exp' and p['alpha_dirichlet'] in (0.1, 0.3, 10.0)
    assert p['rounds'] == 200 and p['relabel_period'] == 0 and p['early_stop_after_relabel_patience'] == 0
    assert p['num_users'] == 10 and p['frac'] == 1 and p['model'] == 'resnet34' and p['ghead'] == 'g_head'
    assert p['local_bs'] == 8 and p['local_ep'] == 5 and p['lr'] == .03 and p['thre'] == 5
    assert p.get('load', '') == '' and p['loss_type'] == 'CE' and p['realign_eval_every'] == 0
    assert p['momentum'] == 0.5 and p['beta'] == 0 and p['gpu'] == 0
    numerics = {'cudnn_benchmark': False, 'cudnn_deterministic': True,
                'deterministic_algorithms': True, 'cublas_workspace_config': ':4096:8'}
    plan.setdefault('numerics', numerics)
    assert plan['numerics'] == numerics
    manifest = source_check(root)
    assert manifest['commit'] == plan['source_commit']
    source = root / 'upstream'
    run_id = f'{cli.method}_seed{cli.seed}'
    checked = root / 'data_checks' / run_id
    work = checked if cli.phase == 'data' else root / 'runs' / run_id
    if cli.phase == 'train' and not (checked / 'PASSED.json').is_file():
        raise RuntimeError('Run the data phase successfully before starting the training phase.')
    data_root = Path(plan['data_root']).expanduser()
    if not data_root.is_absolute():
        data_root = root / data_root
    data_root = data_root.resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    # An exclusive mkdir also prevents two simultaneous launches writing one run.
    work.mkdir(parents=True, exist_ok=False)
    (work / 'cifar_lt').symlink_to(data_root, target_is_directory=True)
    for name in ['output/' + p['dataset'], 'output/relabels', 'output/logs', 'audit', 'checkpoints']:
        (work / name).mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    sys.path.insert(0, str(source))
    os.environ['MPLBACKEND'] = 'Agg'
    if cli.phase == 'data':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    assert 'torch' not in sys.modules
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import numpy as np
    import torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    def numerics_state():
        return {'cudnn_benchmark': torch.backends.cudnn.benchmark,
                'cudnn_deterministic': torch.backends.cudnn.deterministic,
                'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}

    assert numerics_state() == plan['numerics']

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
               'method': cli.method, 'seed': cli.seed, 'dataset': p['dataset'],
               'alpha_dirichlet': p['alpha_dirichlet'], 'IF': p['IF'], 'numerics': numerics_state()})
    state = {'started': time.monotonic(), 'last_round_time': time.monotonic(), 'client_rows': [],
             'partition': None, 'rows': []}

    def capture_rng():
        return {'python': random.getstate(), 'numpy': np.random.get_state(),
                'torch_cpu': torch.get_rng_state(),
                'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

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

    def audit_partition(scope):
        args = scope['args']
        users, tests = scope['dict_users'], scope['dict_localtest']
        train, test = scope['dataset_train'], scope['dataset_test']
        train_ids = [sorted(int(v) for v in users[i]) for i in range(args.num_users)]
        test_ids = [sorted(int(v) for v in tests[i]) for i in range(args.num_users)]
        train_order = [[int(v) for v in list(users[i])] for i in range(args.num_users)]
        test_order = [[int(v) for v in list(tests[i])] for i in range(args.num_users)]
        flat = [v for ids in train_ids for v in ids]
        assert numerics_state() == plan['numerics']
        assert args.dataset == p['dataset'] and args.num_classes == p['num_classes']
        assert args.seed == cli.seed and args.alpha_dirichlet == p['alpha_dirichlet']
        assert args.IF == p['IF'] and args.imbtype == 'exp' and not args.balanced_global and not args.iid
        assert args.relabel_start == 180 and args.rounds == 200 and args.relabel_period == 0
        class_counts = [int((50000 / args.num_classes) * args.IF ** (i / (args.num_classes - 1.0)))
                        for i in range(args.num_classes)]
        assert args.num_users == 10 and len(train) == sum(class_counts) and len(test) == 10000
        assert len(flat) == len(set(flat)) == len(train)
        assert set(flat) == set(range(len(train)))
        assert min(map(len, train_ids)) > 0 and min(map(len, test_ids)) > 0
        targets = np.asarray(train.targets, dtype=np.int64)
        actual_test_counts = [np.bincount(np.asarray(test.targets)[ids], minlength=args.num_classes).tolist() for ids in test_ids]
        assert np.bincount(targets, minlength=args.num_classes).tolist() == class_counts
        assert np.bincount(np.asarray(test.targets), minlength=args.num_classes).tolist() == [10000 // args.num_classes] * args.num_classes
        identity = {'train_ids': train_ids, 'local_test_ids': test_ids,
                    'train_iteration_order': train_order, 'local_test_iteration_order': test_order,
                    'images_sha256': hashlib.sha256(np.asarray(train.data).tobytes()).hexdigest(),
                    'targets_sha256': hashlib.sha256(targets.tobytes()).hexdigest()}
        partition_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        if plan.get('expected_partition_sha256'):
            assert plan['expected_partition_sha256'] == partition_hash, 'Control differs from paired experiment'
        record = dict(identity, partition_sha256=partition_hash, seed=cli.seed,
                      dataset=args.dataset, num_classes=args.num_classes, alpha_dirichlet=args.alpha_dirichlet,
                      IF=args.IF, imbalance_ratio=round(1 / args.IF),
                      method=cli.method, train_sizes=list(map(len, train_ids)),
                      local_test_sizes=list(map(len, test_ids)),
                      train_class_counts=np.bincount(targets, minlength=args.num_classes).tolist(),
                      client_train_class_counts=scope['datasetObj'].training_set_distribution.tolist(),
                      actual_local_test_class_counts=actual_test_counts,
                      source_commit=manifest['commit'])
        write_json(work / 'PARTITION.json', record)
        state['partition'] = record
        if cli.phase != 'data':
            pre = checked / 'PARTITION.json'
            assert json.loads(pre.read_text(encoding='utf8'))['partition_sha256'] == partition_hash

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
                   'metrics_history': state['rows'],
                   'optimizer_state': 'Upstream rebuilds SGD for every client/local call; no persistent round-boundary optimizer',
                   'control': {'max_overall': scope.get('max_overall', 0),
                               'overall_peak': scope.get('overall_peak', 0),
                               'last_peak_rnd_after_relabel': scope.get('last_peak_rnd_after_relabel')}}
        path = work / 'checkpoints' / name
        tmp = path.with_suffix('.tmp')
        torch.save(payload, tmp)
        tmp.replace(path)
        byte_count = path.stat().st_size
        model_hash = weights_hash(payload)
        after = capture_rng()
        if rng_hash(before) != rng_hash(after):
            raise RuntimeError('Observation/checkpoint code changed RNG state')
        note = {'round': rnd, 'weights_sha256': model_hash, 'rng_sha256': rng_hash(before),
                'partition_sha256': state['partition']['partition_sha256'],
                'file': name, 'bytes': byte_count}
        if rnd in plan['checkpoint_rounds']:
            fixed = work / 'checkpoints' / ('round%03d.pt' % rnd)
            # Atomic replacement of latest.pt on the next round leaves this immutable inode intact.
            os.link(path, fixed)
            write_json(fixed.with_suffix('.json'), dict(note, file=fixed.name))
        return note

    def audit_initialized(scope):
        assert scope['args'].load == '' and scope['rndstart'] == 0
        assert scope['args'].early_stop_after_relabel_patience == 0
        assert scope['g_head'].bias is not None
        assert len(scope['l_heads']) == 10
        assert scope['g_head'].out_features == p['num_classes']
        assert all(head.out_features == p['num_classes'] for head in scope['l_heads'])
        assert scope['g_aux'].out_features == p['num_classes']
        state['fixed_head'] = cpu_state(scope['g_head'])
        note = save_complete(scope, -1)
        note.update(initial_snapshot='Transient until first completed round', numerics=numerics_state())
        note.update(source_commit=manifest['commit'], seed=cli.seed, method=cli.method,
                    torch=torch.__version__, cuda=torch.version.cuda,
                    device=torch.cuda.get_device_name(0),
                    ssec_mean_norm=float(scope['g_head'].weight.detach().norm(dim=1).mean()))
        write_json(work / 'INITIAL.json', note)

    def audit_client(scope):
        state['client_rows'].append({'round': int(scope['rnd']), 'client': int(scope['client_id']),
                                     'loss': float(scope['loss_local']),
                                     'relabeled': int(scope['_relabel_fflag'])})

    def audit_round(scope):
        rnd = int(scope['rnd'])
        assert numerics_state() == plan['numerics']
        assert all(torch.equal(v, state['fixed_head'][k]) for k, v in cpu_state(scope['g_head']).items())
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
        if rnd < scope['args'].relabel_start:
            assert row['relabel_num'] == 0
        else:
            caches = sorted((work / 'output/relabels').glob('*.pkl'))
            assert len(caches) == 10, 'Expected one persistent relabel cache per client'
            hashes = {p.name: digest(p) for p in caches}
            cached_count = sum(len(pickle.loads(p.read_bytes())['relabel_flag']) for p in caches)
            assert row['relabel_num'] == cached_count
            if 'relabel_hashes' in state:
                assert hashes == state['relabel_hashes'], 'One-shot relabel cache changed'
            else:
                state['relabel_hashes'] = hashes
                write_json(work / 'RELABEL_AUDIT.json', {'round': rnd, 'count': cached_count, 'files_sha256': hashes})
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
    main_if = next(n for n in tree.body if isinstance(n, ast.If)
                   and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name)
                   and n.test.left.id == '__name__')
    # Mirror the deterministic numerical settings of the paired improved runs.
    benchmark = [node for node in main_if.body if isinstance(node, ast.Assign)
                 and any(ast.unparse(t) == 'torch.backends.cudnn.benchmark' for t in node.targets)]
    assert len(benchmark) == 1
    benchmark[0].value = ast.Constant(value=False)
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
        client_loop.body.append(ast.parse('audit_client(globals())').body[0])
        loop.body.append(ast.parse('audit_round(globals())').body[0])
    ast.fix_missing_locations(tree)
    instrumented = ast.unparse(tree)
    (work / 'audit/instrumented_entry.py').write_text(instrumented, encoding='utf8')
    scope = {'__name__': '__main__', '__file__': str(path), 'audit_partition': audit_partition,
             'audit_initialized': audit_initialized, 'audit_client': audit_client, 'audit_round': audit_round}
    exec(compile(tree, str(path), 'exec'), scope)

    if cli.phase == 'data':
        write_json(work / 'PASSED.json', {'time': utc(), 'partition_sha256': state['partition']['partition_sha256']})
        print(json.dumps({'phase': 'data', 'method': cli.method, 'seed': cli.seed,
                          'train_sizes': state['partition']['train_sizes'], 'passed': True}))
        return

    assert [r['round'] for r in state['rows']] == list(range(plan['parameters']['rounds']))
    row = state['rows'][-1]
    result = {'method': cli.method, 'seed': cli.seed, 'round': row['round'], 'completed_at': utc(),
              'source_commit': manifest['commit'], 'partition_sha256': state['partition']['partition_sha256'],
              'global_raw': {'overall': row['global_acc'], 'head': row['global_head'],
                             'middle': row['global_middle'], 'tail': row['global_tail']},
              'local': {'accuracy': row['local_acc'], 'macro_f1': row['local_macro_f1'],
                        'weighted_f1': row['local_weighted_f1']},
              'relabel_num': row['relabel_num'], 'elapsed_seconds': row['elapsed_seconds']}
    assert len(state['relabel_hashes']) == p['num_users']
    assert json.loads((work / 'RELABEL_AUDIT.json').read_text())['round'] == 180
    result.update(dataset=p['dataset'], num_classes=p['num_classes'], alpha_dirichlet=p['alpha_dirichlet'],
                  IF=p['IF'], imbalance_ratio=round(1 / p['IF']), numerics=numerics_state(),
                  hard_refresh_rounds=[180], fixed_ssec_preserved=True, rbl_enabled=False, distillation=False,
                  runner_sha256=digest(__file__), plan_sha256=digest(root / 'plan.json'))
    write_json(work / 'FINAL.json', result)
    write_json(work / 'PROGRESS.json', dict(result, status='completed', completed_rounds=plan['parameters']['rounds']))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
