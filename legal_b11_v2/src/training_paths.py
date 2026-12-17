"""Enumerate main and independent full-corpus runs for accounting and plotting."""
import os
from pathlib import Path


def training_files(filename):
    workspace=Path(os.environ['W'])
    for base in (workspace,workspace/'branches/cpt_full'):
        yield from sorted((base/'checkpoints').glob('*/*/*/'+filename))


def stage_name(parent):
    if parent.get('recipe')=='full':
        return 'cpt_full'
    return parent['stage']
