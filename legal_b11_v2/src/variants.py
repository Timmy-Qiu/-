"""Resolve named ablations and seed repeats without conflating their adapters."""
from series import checkpoint


def decode(label):
    variant, _, seed_text = label.partition('@')
    seed = int(seed_text) if seed_text else 7
    if variant in ('disc500', 'disc2k'):
        return 'disc_sft', seed, variant
    if variant in ('mix500', 'mix2k'):
        return 'sft', seed, variant
    return variant, seed, None


def resolve(scale, label):
    stage, seed, recipe = decode(label)
    return checkpoint(scale, stage, seed, recipe)


def parent_labels(label):
    stage, sep, seed = label.partition('@')
    parent = {'sft':'base', 'cpt':'base', 'cpt_sft':'sft', 'dpo':'cpt_sft', 'grpo':'cpt_sft',
              'dpo_grpo':'dpo', 'sft_grpo':'sft', 'disc500':'base', 'disc2k':'disc500',
              'mix500':'base', 'mix2k':'mix500'}.get(stage)
    if not parent:
        return None
    return parent + (sep + seed if parent != 'base' else '')
