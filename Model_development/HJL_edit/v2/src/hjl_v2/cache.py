"""Validate and reuse the original HJL raw-RNA cache without changing inputs."""
from pathlib import Path
import hashlib
import json


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def validate_cache(settings, knowledge_path):
    cache = Path(settings['data_cache']).resolve()
    manifest = read(cache / 'manifest.json')
    if not manifest.get('complete'):
        raise ValueError('Original RNA cache is incomplete')
    if settings.get('expr_npy') is not None:
        raise ValueError('This matched experiment requires original raw expression')
    if manifest['identity']['knowledge_sha256'] != sha(knowledge_path):
        raise ValueError('Knowledge assets differ from original v0 cache identity')
    for name in ('source_h5ad', 'source_split', 'genes'):
        path = Path(settings[name])
        expected = manifest['identity']['sources'][name]
        stat = path.stat()
        if str(path) != expected['path'] or stat.st_size != expected['bytes'] or stat.st_mtime_ns != expected['mtime_ns']:
            raise ValueError(f'Cache source identity mismatch: {name}')
    for name in ('expression.npz', 'metadata.npz', 'genes.json', 'names.json'):
        path = cache / name
        expected = manifest['files'][name]
        stat = path.stat()
        if str(path) != expected['path'] or stat.st_size != expected['bytes'] or stat.st_mtime_ns != expected['mtime_ns']:
            raise ValueError(f'Cache artifact identity mismatch: {name}')
        if sha(path) != expected['sha256']:
            raise ValueError(f'Cache content hash mismatch: {name}')
    return manifest


def load_data(settings, knowledge, knowledge_path, progress):
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from data import CellData

    manifest = validate_cache(settings, knowledge_path)
    cache = Path(settings['data_cache'])
    progress('loading_local_rna_cache', cache=str(cache), cache_verified_by_sha256=True)
    matrix = sparse.load_npz(cache / 'expression.npz').tocsr()
    genes, names = read(cache / 'genes.json'), read(cache / 'names.json')
    with np.load(cache / 'metadata.npz', allow_pickle=False) as archive:
        metadata = {name: archive[name] for name in archive.files}
    expected_genes = [line.strip() for line in Path(settings['genes']).read_text().splitlines() if line.strip()]
    if genes != expected_genes or genes != knowledge['genes'].astype(str).tolist():
        raise ValueError('Original, cache and knowledge gene orders differ')
    if matrix.shape != tuple(manifest['shape']) or matrix.shape[1] != len(genes):
        raise ValueError('Cached expression shape differs')
    if any(values.shape != (matrix.shape[0],) for values in metadata.values()):
        raise ValueError('Cached metadata rows differ')
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError('Cached RNA is not finite nonnegative logCP10k')
    fold = metadata.pop('fold')
    split = pd.read_csv(settings['source_split'], sep='\t', dtype=str)
    if split.donor.duplicated().any() or not set(split.split) <= {'train', 'val', 'test'}:
        raise ValueError('Invalid original donor split')
    mapping = split.set_index('donor')['split'].map({'train': 2, 'val': 1, 'test': 0}).to_dict()
    expected_fold = np.asarray([mapping[names['donor'][int(d)]] for d in metadata['donor']])
    if not np.array_equal(fold, expected_fold) or set(np.unique(fold)) != {0, 1, 2}:
        raise ValueError('Cached donor partitions differ from original split')
    return CellData(matrix, genes, names=names, **metadata), fold
