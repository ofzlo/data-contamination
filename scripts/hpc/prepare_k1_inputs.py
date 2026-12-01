"""Integrate existing pristine source data for K-1 without changing frozen inputs."""
from collections import defaultdict
from pathlib import Path
import os
import shutil
import zipfile

from contam.config import load_config, read_json, write_json
from contam.data.exposure import exposure_ids
from contam.data.freeze import verify
from contam.data.nocaps import EXPECTED_DOMAIN_COUNTS, N_REFS, domain_counts, normalize_ref
from contam.data.splits import check_annotations, normalize_domain


def normalize_official(obj):
    images = obj['images']
    ids = {int(image['id']) for image in images}
    if len(ids) != len(images):
        raise ValueError('Duplicate NoCaps image IDs')
    refs = defaultdict(list)
    for annotation in obj['annotations']:
        image_id = int(annotation['image_id'])
        if image_id not in ids:
            raise ValueError(f'Unknown annotation image ID: {image_id}')
        refs[image_id].append(normalize_ref(annotation['caption']))
    rows = []
    for image in sorted(images, key=lambda image: int(image['id'])):
        image_id, oi = int(image['id']), image['open_images_id']
        if len(oi) != 16 or any(char not in '0123456789abcdef' for char in oi):
            raise ValueError(f'Invalid Open Images ID: {oi}')
        if image['file_name'] != f'{oi}.jpg':
            raise ValueError(f'Unexpected NoCaps filename: {image["file_name"]}')
        if len(refs[image_id]) != N_REFS:
            raise ValueError(f'Image {image_id} has {len(refs[image_id])} refs, expected {N_REFS}')
        rows.append({'image_id': image_id, 'file_name': image['file_name'],
                     'open_images_id': oi, 'domain': normalize_domain(image['domain']),
                     'refs': refs[image_id]})
    return {'meta': {'source': ['nocaps_val_annotations.json'], 'n_images': len(rows),
                     'ref_normalization': {'strip_whitespace': True, 'strip_trailing_not_sign': True}},
            'images': rows}


def link_once(link, target):
    link, target = Path(link), Path(target).resolve(strict=True)
    if link.exists() or link.is_symlink():
        if link.resolve() != target:
            raise RuntimeError(f'Refusing to replace {link}; expected target {target}')
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


def main():
    if os.environ.get('SLURM_JOB_NAME') != 'k1_prepare' or not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('Run only through the k1_prepare SBATCH job')
    cfg = load_config()
    verify(cfg)
    paths = cfg['paths']
    project = Path(__file__).resolve().parents[3]
    source = project / 'data/nocaps/evaluation_only/nocaps_val_annotations.json'
    normalized = normalize_official(read_json(source))
    rows = normalized['images']
    assert len(rows) == 4500 and domain_counts(rows) == EXPECTED_DOMAIN_COUNTS
    split = read_json(paths['splits_dir'] / 'split_A.json')
    check_annotations(split, rows)
    ids = set(exposure_ids(split, rows, 1000))
    assert len(ids) == 1000
    print('CHECKPOINT: normalized references and domains match frozen split A', flush=True)
    out = paths['annotations']
    if out.exists():
        if read_json(out) != normalized:
            raise RuntimeError(f'Refusing to replace different normalized annotations: {out}')
    else:
        write_json(normalized, out)
    for row in rows:
        oi = row['open_images_id']
        link_once(paths['images_dir'] / row['file_name'], project / f'data/nocaps/images/{oi[:2]}/{oi}.jpg')
    link_once(paths['llava_mix'], project / 'data/training/llava_instruct_150k/llava_v1_5_mix665k.json')
    print('CHECKPOINT: 4500 flat NoCaps image links and existing 665K JSON linked', flush=True)
    samedist = read_json(paths['splits_dir'] / 'samedist_A.json')
    selected = [row for row in samedist['rows'] if int(row['nocaps_image_id']) in ids]
    assert len(selected) == 1000
    archive = project / 'data/audit/coco-pixels/archive/train2017.zip'
    created = 0
    with zipfile.ZipFile(archive) as zf:
        for row in selected:
            name = row['coco_file_name']
            if Path(name).name != name or not name.endswith('.jpg'):
                raise ValueError(f'Invalid frozen COCO filename: {name}')
            target = paths['llava_images'] / 'coco/train2017' / name
            if target.exists():
                if not target.is_file():
                    raise RuntimeError(f'Expected a regular image file: {target}')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix('.jpg.preparing')
            with zf.open(f'train2017/{name}') as src, tmp.open('xb') as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(target)
            created += 1
    print(f'CHECKPOINT: {len(selected)} exposed SameDist COCO images ready; {created} extracted', flush=True)
    verify(cfg)
    print('CHECKPOINT: input preparation PASS; frozen inputs unchanged', flush=True)
    print('K-2 still needs a complete general-pool image root; only K-1 exposure images were staged', flush=True)


if __name__ == '__main__':
    main()
