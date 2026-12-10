#!/usr/bin/env python3
"""Prepare frozen LangCell text and typed GG/DG graph inputs on CPU."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from hjl_edit.prepare import (DEFAULT_CHECKPOINT, DEFAULT_DISEASES, DEFAULT_PRIOR,
                              DEFAULT_TOKENIZER, prepare_knowledge)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--prior-inputs', type=Path, default=DEFAULT_PRIOR)
    parser.add_argument('--disease-assets', type=Path, default=DEFAULT_DISEASES)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--tokenizer', type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    prepare_knowledge(args.root, prior_inputs=args.prior_inputs, disease_assets=args.disease_assets,
                      checkpoint=args.checkpoint, tokenizer=args.tokenizer, force=args.force)


if __name__ == '__main__':
    main()
