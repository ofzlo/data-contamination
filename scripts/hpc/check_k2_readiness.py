"""Read-only K-2 checks; write evidence only, never download assets or start training."""
from collections import Counter
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from contam.config import file_sha256, load_config, read_json, write_json
from contam.data.freeze import DEFAULT_LOCK, verify
from contam.train import check_run_spec_frozen

TARGETS = ('G2_Paired_d1_s2', 'G2_SameDist_d1_s2', 'G2_Caption_d1_s1',
           'G1_Paired_d4_s2', 'G1_SameDist_d4_s2')


def image_availability(names, root):
    """Existence/read-access only: sources are assumed pristine; do not decode images."""
    result = {}
    parents = {}
    for name in sorted(names):
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError(f'Unsafe training image path: {name}')
        parent = root / path.parent
        if parent not in parents:
            parents[parent] = {p.name for p in parent.iterdir()} if parent.is_dir() else set()
        result[name] = path.name in parents[parent] and (root / path).is_file() and os.access(root / path, os.R_OK)
    return result


def image_decode_errors(names, root):
    """Fully decode every available required image without altering source files."""
    def check(name):
        try:
            with Image.open(root / name) as image:
                image.load()
            return None
        except Exception as error:
            return {'image': name, 'error': f'{type(error).__name__}: {error}'}

    with ThreadPoolExecutor(max_workers=4) as pool:
        return [error for error in pool.map(check, sorted(names)) if error is not None]


def main():
    if os.environ.get('SLURM_JOB_NAME') != 'k2_checks' or not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('Run only through the k2_checks SBATCH job')
    cfg = load_config()
    out = Path(os.environ['EVIDENCE'])
    report = {'targets': {}, 'failures': [], 'warnings': [], 'training_submitted': False}
    try:
        verify(cfg)
        report['frozen_inputs'] = 'PASS'
    except Exception as error:
        report['failures'].append(f'Frozen inputs: {type(error).__name__}: {error}')
    paths_by_run, digests = {}, {}
    for run_id in TARGETS:
        try:
            gate, condition, dose, slot = run_id.split('_')
            dose, slot = int(dose[1:]), int(slot[1:])
            path = cfg['paths']['outputs_dir'] / 'runs' / gate / f'{run_id}.json'
            spec = read_json(path)
            assert (spec['run_id'], spec['gate'], spec['condition'], spec['d'], spec['seed_slot']) == (run_id, gate, condition, dose, slot)
            assert spec['split'] == 'A' and spec['M'] == 130000 and spec['N_exp'] == 1000
            assert spec['train_seed'] == cfg['training']['seeds'][slot]
            assert spec['model'] == cfg['models']['main']
            check_run_spec_frozen(cfg, spec, DEFAULT_LOCK)
            assert spec['manifest_lock_sha256'] == file_sha256(DEFAULT_LOCK)
            data_path = Path(spec['data']['path'])
            if data_path not in digests:
                digests[data_path] = file_sha256(data_path)
            assert digests[data_path] == spec['data']['sha256']
            data = read_json(data_path)
            assert len(data) == 130000
            names = {row['image'] for row in data if row.get('image')}
            assert all(isinstance(name, str) for name in names)
            paths_by_run[run_id] = names
            report['targets'][run_id] = {'spec': 'PASS', 'examples': len(data), 'unique_images': len(names)}
            del data
        except Exception as error:
            report['failures'].append(f'{run_id}: {type(error).__name__}: {error}')
    all_names = set().union(*paths_by_run.values())
    available = image_availability(all_names, cfg['paths']['llava_images'])
    missing = sorted(name for name, ok in available.items() if not ok)
    assert len(missing) + sum(available.values()) == len(all_names)
    report['images'] = {'root': str(cfg['paths']['llava_images']), 'unique_required': len(all_names),
                        'present_readable': sum(available.values()), 'missing_or_unreadable': len(missing),
                        'missing_by_component': dict(Counter(str(Path(name).parent) for name in missing)),
                        'decode_check': 'pending'}
    with (out / 'missing-images.jsonl').open('w') as stream:
        for name in missing:
            stream.write(json.dumps({'image': name}) + '\n')
    print(f'Checking full image decoding for {sum(available.values())} files', flush=True)
    decode_errors = image_decode_errors({name for name, ok in available.items() if ok}, cfg['paths']['llava_images'])
    write_json(decode_errors, out / 'image-decode-errors.json')
    report['images']['decode_check'] = 'FAIL' if decode_errors else 'PASS'
    report['images']['decode_failures'] = len(decode_errors)
    if decode_errors:
        report['failures'].append(f'{len(decode_errors)} required images fail full decoding')
    for run_id, names in paths_by_run.items():
        report['targets'][run_id]['missing_images'] = sum(not available[name] for name in names)
    if missing:
        report['failures'].append(f'{len(missing)} required unique images are missing or unreadable')
    try:
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoProcessor
        snapshot = Path(snapshot_download(cfg['models']['main'], local_files_only=True))
        AutoConfig.from_pretrained(snapshot, local_files_only=True)
        AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        index = snapshot / 'model.safetensors.index.json'
        if not index.exists():
            index = snapshot / 'pytorch_model.bin.index.json'
        weights = set(read_json(index)['weight_map'].values()) if index.exists() else {
            name for name in ('model.safetensors', 'pytorch_model.bin') if (snapshot / name).is_file()}
        if not weights or any(not (snapshot / name).is_file() or (snapshot / name).stat().st_size == 0 for name in weights):
            raise RuntimeError('Model weight files are absent or incomplete in the cached snapshot')
        report['model_cache'] = {'status': 'PASS', 'snapshot': str(snapshot), 'weight_files': len(weights),
                                 'bytes': sum((snapshot / name).stat().st_size for name in weights)}
    except Exception as error:
        report['model_cache'] = {'status': 'FAIL', 'reason': f'{type(error).__name__}: {error}'}
        report['failures'].append('Offline base-model/processor/weight cache is not ready')
    checkpoint = cfg['paths']['ckpt_dir']
    ancestor = checkpoint
    while not ancestor.exists():
        ancestor = ancestor.parent
    report['checkpoint_storage'] = {'path': str(checkpoint), 'existing_ancestor': str(ancestor),
                                     'writable': os.access(ancestor, os.W_OK | os.X_OK),
                                     'filesystem_free_bytes_not_user_quota': shutil.disk_usage(ancestor).free}
    if not report['checkpoint_storage']['writable']:
        report['failures'].append('Checkpoint parent is not writable')
    t = cfg['training']
    assert t['global_batch_size'] % t['micro_batch_size'] == 0
    report['scheduler_dry_runs'] = {}
    for run_id in TARGETS:
        command = ['sbatch', '--test-only', '--account=grp_yyang305', '--qos=public',
                   '--exclude=sc006', f'--job-name={run_id}_train', f'--chdir={Path.cwd()}',
                   f'--export=ALL,CONTAM_PY={Path(sys.executable)},CONTAM_CKPT_DIR={checkpoint},RUN_SPECS=outputs/runs/{run_id.split("_")[0]}/{run_id}.json',
                   'scripts/run_train.sh']
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=45)
            report['scheduler_dry_runs'][run_id] = {'exit_code': result.returncode, 'output': result.stdout + result.stderr}
            if result.returncode:
                report['failures'].append(f'Scheduler test-only validation failed: {run_id}')
        except Exception as error:
            report['failures'].append(f'Scheduler test-only validation {run_id}: {type(error).__name__}: {error}')
    report['warnings'].append('No 7B model forward/backward, model-level GPU smoke, or cross-server numerical comparison was run by this CPU readiness check')
    report['warnings'].append('Scheduler dry runs validate resource requests only; they do not start jobs or validate actual training runtime/peak memory')
    report['ready'] = not report['failures']
    write_json(report, out / 'readiness.json')
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report['ready'] else 1


if __name__ == '__main__':
    sys.exit(main())
