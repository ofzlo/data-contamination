"""Stage only K-2's required image union; never overwrite sources or training JSON."""
from pathlib import Path, PurePosixPath
import json
import os
import shutil
import tarfile
import tempfile
import zipfile

from PIL import Image
from contam.config import load_config, read_json
from contam.data.freeze import verify
from check_k2_readiness import TARGETS


def destination(name, component, required):
    """Match canonical suffixes only; reject traversal even in unused members."""
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Unsafe archive member: {name}')
    # OCR mirror retains published GIF/PNG extensions; frozen LLaVA paths use .jpg.
    variants = [path]
    if component == 'ocr_vqa' and path.suffix.lower() in {'.gif', '.png', '.jpeg'}:
        variants.append(path.with_suffix('.jpg'))
    matches = {f'{component}/' + '/'.join(variant.parts[i:])
               for variant in variants for i in range(len(variant.parts))} & required
    if len(matches) > 1:
        raise ValueError(f'Ambiguous archive member: {name}')
    return next(iter(matches), None)


def save_image(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    # Refuse symlinked output directories outside the configured image root (checked by caller).
    fd, temporary = tempfile.mkstemp(prefix='.k2-', dir=target.parent)
    try:
        with os.fdopen(fd, 'wb') as output:
            shutil.copyfileobj(source, output)
        with Image.open(temporary) as image:
            image.verify()
        os.link(temporary, target)  # Atomic publication, never replace an existing file.
    finally:
        os.unlink(temporary)


def stage(archive, component, required, root):
    pending = {name for name in required if name.startswith(component + '/') and not (root / name).exists()}
    created = 0
    seen = set()

    def consume(name, regular, opener):
        nonlocal created
        canonical = destination(name, component, pending)
        if canonical is None:
            return
        if not regular or canonical in seen:
            raise ValueError(f'Nonregular or duplicate required member: {name}')
        seen.add(canonical)
        target = root / canonical
        if not target.parent.resolve().is_relative_to(root.resolve()):
            raise ValueError(f'Output escapes image root: {target}')
        with opener() as source:
            save_image(source, target)
        created += 1

    def select(members):
        selected = {}
        for name, member in members:
            canonical = destination(name, component, pending)
            if canonical is None:
                continue
            exact = PurePosixPath(name).suffix == PurePosixPath(canonical).suffix
            if canonical in selected:
                previous_exact = selected[canonical][0]
                if exact == previous_exact:
                    raise ValueError(f'Duplicate required member: {name}')
                if previous_exact:
                    continue
            selected[canonical] = (exact, name, member)
        return [(name, member) for _, name, member in selected.values()]

    if pending:
        if archive.suffix == '.zip':
            with zipfile.ZipFile(archive) as source:
                for _, member in select((member.filename, member) for member in source.infolist()):
                    mode = member.external_attr >> 16
                    consume(member.filename, not member.is_dir() and (mode & 0o170000) != 0o120000,
                            lambda member=member: source.open(member))
        else:
            with tarfile.open(archive, 'r:*') as source:
                for _, member in select((member.name, member) for member in source.getmembers()):
                    consume(member.name, member.isfile(), lambda member=member: source.extractfile(member))
    missing = sorted(name for name in pending if not (root / name).is_file())
    print(json.dumps({'component': component, 'archive': str(archive), 'created': created,
                      'missing': len(missing), 'missing_examples': missing[:10]}), flush=True)
    if missing:
        raise RuntimeError(f'{component}: archive lacks {len(missing)} required images')


def main():
    if os.environ.get('SLURM_JOB_NAME') != 'k2_stage' or not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('Submit stage_k2_images.sbatch; do not stage on the agent node')
    cfg = load_config()
    verify(cfg)
    required = set()
    for run in TARGETS:
        spec = read_json(cfg['paths']['outputs_dir'] / 'runs' / run.split('_')[0] / f'{run}.json')
        required.update(row['image'] for row in read_json(spec['data']['path']) if row.get('image'))
    for name in required:
        if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:
            raise ValueError(f'Unsafe required path: {name}')
    project = Path(__file__).resolve().parents[3]
    mirror = project / 'data/training/hf_image_archives/sanaka87/4a73daee7c0fd49c9fc92d3a46f80354bbdd6c16'
    archives = {
        'coco': project / 'data/audit/coco-pixels/archive/train2017.zip',
        'gqa': project / 'data/audit/instruction-archives/gqa/archive/gqa_images/images.zip',
        'textvqa': project / 'data/audit/instruction-archives/textvqa/archive/textvqa_train_val_images/train_val_images.zip',
        'ocr_vqa': mirror / 'ocr_vqa.tar', 'vg': mirror / 'vg.tar',
    }
    component = os.environ['K2_COMPONENT']
    archive = Path(os.environ['K2_ARCHIVE']) if os.environ.get('K2_ARCHIVE') else archives[component]
    if not archive.is_file():
        raise FileNotFoundError(archive)
    stage(archive, component, required, cfg['paths']['llava_images'])
    verify(cfg)
    print(f'PASS: {component} staged; frozen inputs unchanged', flush=True)


if __name__ == '__main__':
    main()
