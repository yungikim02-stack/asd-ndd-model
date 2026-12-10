"""Donor-disjoint splits and balanced cell bags for disease supervision.

Readout row ``i`` always belongs to metadata row ``i``, independently of the
DataFrame index. Cache producers must additionally verify the exact cell-ID
order before passing their arrays here. Labels select training bags only; they
never enter the readout features.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
import torch


REQUIRED_COLUMNS = ("cell_id", "donor_id", "diagnosis", "cell_type", "context")


def _validated_metadata(metadata: pd.DataFrame, num_classes: int = 2) -> pd.DataFrame:
    classes = _positive_integer(num_classes, "num_classes", 2)
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame")
    if not metadata.columns.is_unique:
        raise ValueError("metadata column names must be unique")
    missing = sorted(set(REQUIRED_COLUMNS) - set(metadata.columns))
    if missing:
        raise ValueError(f"metadata is missing required columns: {missing}")
    if metadata.empty:
        raise ValueError("metadata must contain at least one cell")
    frame = metadata.loc[:, REQUIRED_COLUMNS].copy().reset_index(drop=True)
    for column in ("cell_id", "donor_id", "cell_type", "context"):
        values = frame[column]
        if values.isna().any():
            raise ValueError(f"metadata {column} must contain nonempty IDs")
        strings = values.astype(str)
        if strings.str.strip().eq("").any():
            raise ValueError(f"metadata {column} must contain nonempty IDs")
        frame[column] = strings
    if frame["cell_id"].duplicated().any():
        raise ValueError("cell_id must be unique across metadata")
    labels = frame["diagnosis"]
    if labels.isna().any() or not labels.isin(range(classes)).all():
        description = "binary 0/1" if classes == 2 else f"an integer in 0..{classes - 1}"
        raise ValueError(f"diagnosis must be {description} for every cell")
    frame["diagnosis"] = labels.astype(np.int64)
    inconsistent = frame.groupby("donor_id", observed=True)["diagnosis"].nunique()
    inconsistent = inconsistent[inconsistent != 1].index.tolist()
    if inconsistent:
        raise ValueError(f"each donor must have one diagnosis across contexts: {inconsistent}")
    return frame


def _donor_ids(values: Sequence[Any], name: str) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of donor IDs, not a string")
    result = []
    for value in values:
        if not np.isscalar(value) or pd.isna(value) or not str(value).strip():
            raise ValueError(f"{name} must contain nonempty donor IDs")
        result.append(str(value))
    if len(result) != len(set(result)):
        raise ValueError(f"{name} contains duplicate donor IDs")
    return sorted(result)


def _split_manifest(
    frame: pd.DataFrame,
    train_donors: Sequence[Any],
    val_donors: Sequence[Any],
    test_donors: Sequence[Any],
    num_classes: int = 2,
) -> dict[str, Any]:
    splits = {
        "train": _donor_ids(train_donors, "train_donors"),
        "val": _donor_ids(val_donors, "val_donors"),
        "test": _donor_ids(test_donors, "test_donors"),
    }
    if not splits["train"]:
        raise ValueError("train_donors must contain at least one donor")
    known = set(frame["donor_id"])
    seen: set[str] = set()
    for name, donors in splits.items():
        unknown = sorted(set(donors) - known)
        if unknown:
            raise ValueError(f"{name} contains unknown donor IDs: {unknown}")
        overlap = sorted(seen.intersection(donors))
        if overlap:
            raise ValueError(f"donor split overlap: {overlap}")
        seen.update(donors)
    diagnoses = frame.groupby("donor_id", observed=True)["diagnosis"].first()
    counts: dict[str, Any] = {
        "metadata_cells": len(frame),
        "metadata_donors": len(known),
    }
    for name, donors in splits.items():
        counts[name] = {
            "donors": len(donors),
            "cells": int(frame["donor_id"].isin(donors).sum()),
            "donors_by_label": {
                str(label): sum(int(diagnoses.loc[donor]) == label for donor in donors)
                for label in range(num_classes)
            },
        }
    return {
        "num_classes": num_classes,
        **{f"{name}_donors": donors for name, donors in splits.items()},
        "unassigned_donors": sorted(known - seen),
        "counts": counts,
    }


def validate_donor_split(
    metadata: pd.DataFrame,
    train_donors: Sequence[Any],
    val_donors: Sequence[Any] = (),
    test_donors: Sequence[Any] = (),
    num_classes: int = 2,
) -> dict[str, Any]:
    """Validate genuine donor splits, returning a JSON-serializable manifest.

    The training split must be nonempty. Empty validation/test splits support
    small synthetic checks; callers conducting an experiment must provide their
    held-out donors. Unassigned donors are reported and never silently trained.
    """
    classes = _positive_integer(num_classes, "num_classes", 2)
    return _split_manifest(
        _validated_metadata(metadata, classes), train_donors, val_donors,
        test_donors, classes,
    )


def _positive_integer(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _validated_readouts(readouts: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    if not isinstance(readouts, np.ndarray):
        raise TypeError("readouts must be a numpy ndarray or memmap")
    if readouts.ndim != 2 or readouts.shape[0] != len(frame) or readouts.shape[1] < 1:
        raise ValueError("readouts must have shape [metadata rows, positive feature dimension]")
    if readouts.dtype.kind not in "fiu":
        raise ValueError("readouts must contain real numeric features")
    # Validate float32 outputs with bounded temporary memory, including memmaps.
    rows_per_chunk = max(1, (1 << 20) // readouts.shape[1])
    for start in range(0, len(frame), rows_per_chunk):
        with np.errstate(over="ignore", invalid="ignore"):
            chunk = np.asarray(readouts[start:start + rows_per_chunk], dtype=np.float32)
        if not np.isfinite(chunk).all():
            raise ValueError("readouts must be finite and representable as float32")
    return readouts


def _group_indices(
    frame: pd.DataFrame, donors: Sequence[str], min_cells: int,
) -> dict[tuple[str, str, str], np.ndarray]:
    selected = frame[frame["donor_id"].isin(donors)]
    groups = selected.groupby(["donor_id", "cell_type", "context"], sort=True, observed=True)
    return {
        key: np.asarray(indices, dtype=np.int64)
        for key, indices in groups.groups.items()
        if len(indices) >= min_cells
    }


def _pack_bags(
    readouts: np.ndarray,
    frame: pd.DataFrame,
    keys: list[tuple[str, str, str]],
    row_indices: list[np.ndarray],
    cells_per_bag: int,
) -> dict[str, Any]:
    bags = np.zeros((len(keys), cells_per_bag, readouts.shape[1]), dtype=np.float32)
    mask = np.zeros((len(keys), cells_per_bag), dtype=bool)
    labels, cell_ids = [], []
    for index, rows in enumerate(row_indices):
        bags[index, :len(rows)] = readouts[rows]
        mask[index, :len(rows)] = True
        labels.append(int(frame.iloc[int(rows[0])]["diagnosis"]))
        cell_ids.append(frame.iloc[rows]["cell_id"].tolist())
    return {
        "readouts": torch.from_numpy(bags),
        "cell_mask": torch.from_numpy(mask),
        "labels": torch.tensor(labels, dtype=torch.long),
        "donor_ids": [key[0] for key in keys],
        "cell_types": [key[1] for key in keys],
        "contexts": [key[2] for key in keys],
        "cell_ids": cell_ids,
    }


class DonorBagSampler:
    """Draw one uniform stratum, then equal numbers of independent donors.

    A stratum is a cell type/context pair. A donor must contribute ``min_cells``
    to that stratum. At least two classes must each supply ``donors_per_class``
    distinct training donors; all such supported classes are sampled equally.
    Classes below this threshold are omitted and reported in the manifest.
    This prevents extra contexts or cell abundance from being counted as
    independent biological replication. Batch size can vary across strata.
    """

    def __init__(
        self,
        readouts: np.ndarray,
        metadata: pd.DataFrame,
        train_donors: Sequence[Any],
        cells_per_bag: int = 8,
        min_cells: int = 20,
        donors_per_class: int = 2,
        seed: int = 20261126,
        num_classes: int = 2,
    ) -> None:
        self.cells_per_bag = _positive_integer(cells_per_bag, "cells_per_bag")
        self.min_cells = _positive_integer(min_cells, "min_cells")
        self.donors_per_class = _positive_integer(donors_per_class, "donors_per_class", 2)
        self.num_classes = _positive_integer(num_classes, "num_classes", 2)
        self._metadata = _validated_metadata(metadata, self.num_classes)
        self.readouts = _validated_readouts(readouts, self._metadata)
        self.split_manifest = _split_manifest(
            self._metadata, train_donors, (), (), self.num_classes,
        )
        self.train_donors = self.split_manifest["train_donors"]
        self._groups = _group_indices(self._metadata, self.train_donors, self.min_cells)
        self._rng = np.random.default_rng(seed)
        labels = self._metadata.groupby("donor_id", observed=True)["diagnosis"].first()
        stratum_donors: dict[tuple[str, str], dict[int, list[str]]] = {}
        # Report ineligible strata too, including those with all donors too small.
        train_rows = self._metadata[self._metadata["donor_id"].isin(self.train_donors)]
        for cell_type, context in train_rows[["cell_type", "context"]].itertuples(index=False, name=None):
            stratum_donors.setdefault(
                (cell_type, context), {label: [] for label in range(self.num_classes)},
            )
        for donor, cell_type, context in self._groups:
            stratum_donors[(cell_type, context)][int(labels.loc[donor])].append(donor)
        self._stratum_donors = stratum_donors
        self._supported_classes = {
            stratum: tuple(
                label for label in range(self.num_classes)
                if len(classes[label]) >= self.donors_per_class
            )
            for stratum, classes in stratum_donors.items()
        }
        self.eligible_strata = tuple(sorted(
            stratum for stratum, classes in self._supported_classes.items()
            if len(classes) >= 2
        ))
        summaries = []
        for (cell_type, context), classes in sorted(stratum_donors.items()):
            supported = self._supported_classes[(cell_type, context)]
            omitted = [label for label in range(self.num_classes) if label not in supported]
            summaries.append({
                "cell_type": cell_type,
                "context": context,
                "donors_by_label": {
                    str(label): len(classes[label]) for label in range(self.num_classes)
                },
                "supported_classes": list(supported),
                "omitted_classes": omitted,
                "omitted_donors_by_label": {
                    str(label): len(classes[label]) for label in omitted
                },
                "eligible": (cell_type, context) in self.eligible_strata,
            })
        self.manifest = {
            "train_donors": self.train_donors,
            "cells_per_bag": self.cells_per_bag,
            "min_cells": self.min_cells,
            "donors_per_class": self.donors_per_class,
            "num_classes": self.num_classes,
            "strata": summaries,
        }
        if not self.eligible_strata:
            raise ValueError(
                "no eligible training stratum: need at least "
                f"{self.donors_per_class} independent donors per diagnosis with "
                f">= {self.min_cells} cells each in the same cell_type/context; "
                "at least two supported classes are required; "
                f"observed strata: {summaries}"
            )

    def sample(self) -> dict[str, Any]:
        cell_type, context = self.eligible_strata[
            int(self._rng.integers(len(self.eligible_strata)))
        ]
        classes = self._stratum_donors[(cell_type, context)]
        donors = []
        for label in self._supported_classes[(cell_type, context)]:
            donors.extend(self._rng.choice(
                classes[label], size=self.donors_per_class, replace=False,
            ).tolist())
        self._rng.shuffle(donors)
        keys, rows = [], []
        for donor in donors:
            key = (donor, cell_type, context)
            source = self._groups[key]
            size = min(self.cells_per_bag, len(source))
            keys.append(key)
            rows.append(self._rng.choice(source, size=size, replace=False))
        return _pack_bags(self.readouts, self._metadata, keys, rows, self.cells_per_bag)


class ClassificationDonorSampler:
    """Cover all training donors with balanced diagnosis-classification bags.

    Every requested donor needs one type/context group meeting ``min_cells``;
    other donors' diagnoses or matching strata do not constrain classification.
    Each class has a shuffled donor queue, consumed without replacement before
    beginning another cycle. When a cycle ends partway through a batch, its
    just-selected donors are deferred to the end of the renewed queue so one
    donor never appears twice in a classification batch.

    Batches contain ``num_classes * donors_per_class`` bags. A donor's eligible
    type/context group is chosen uniformly, followed by cells without replacement.
    Small classes cycle more often while every class contributes equally.
    """

    def __init__(
        self,
        readouts: np.ndarray,
        metadata: pd.DataFrame,
        train_donors: Sequence[Any],
        cells_per_bag: int = 8,
        min_cells: int = 20,
        donors_per_class: int = 2,
        seed: int = 20261126,
        num_classes: int = 3,
    ) -> None:
        self.cells_per_bag = _positive_integer(cells_per_bag, "cells_per_bag")
        self.min_cells = _positive_integer(min_cells, "min_cells")
        self.donors_per_class = _positive_integer(donors_per_class, "donors_per_class")
        self.num_classes = _positive_integer(num_classes, "num_classes", 2)
        self._metadata = _validated_metadata(metadata, self.num_classes)
        self.readouts = _validated_readouts(readouts, self._metadata)
        self.split_manifest = _split_manifest(
            self._metadata, train_donors, (), (), self.num_classes,
        )
        self.train_donors = self.split_manifest["train_donors"]
        self._groups = _group_indices(self._metadata, self.train_donors, self.min_cells)
        self._donor_groups: dict[str, list[tuple[str, str, str]]] = {
            donor: [] for donor in self.train_donors
        }
        for key in sorted(self._groups):
            self._donor_groups[key[0]].append(key)
        unrepresented = [donor for donor, groups in self._donor_groups.items() if not groups]
        if unrepresented:
            raise ValueError(
                "classification must represent every requested training donor; "
                f"no cell_type/context bag with >= {self.min_cells} cells for: {unrepresented}"
            )
        labels = self._metadata.groupby("donor_id", observed=True)["diagnosis"].first()
        self._class_donors = {
            label: [donor for donor in self.train_donors if int(labels.loc[donor]) == label]
            for label in range(self.num_classes)
        }
        insufficient_classes = {
            str(label): len(donors) for label, donors in self._class_donors.items()
            if len(donors) < self.donors_per_class
        }
        if insufficient_classes:
            raise ValueError(
                "classification needs at least donors_per_class distinct training donors "
                f"in every class ({self.donors_per_class} requested); "
                f"insufficient class counts: {insufficient_classes}"
            )
        self._rng = np.random.default_rng(seed)
        self._queues: dict[int, deque[str]] = {
            label: deque() for label in range(self.num_classes)
        }
        self.manifest = {
            "sampler": "classification_donor",
            "train_donors": self.train_donors,
            "eligible_donors": self.train_donors.copy(),
            "all_requested_train_donors_represented": True,
            "unrepresented_donors": [],
            "donors_by_label": {
                str(label): len(donors) for label, donors in self._class_donors.items()
            },
            "cells_per_bag": self.cells_per_bag,
            "min_cells": self.min_cells,
            "donors_per_class": self.donors_per_class,
            "num_classes": self.num_classes,
            "eligible_groups": len(self._groups),
            "eligible_source_cells": sum(len(rows) for rows in self._groups.values()),
            "eligible_groups_per_donor": {
                donor: len(groups) for donor, groups in self._donor_groups.items()
            },
            "initial_full_donor_coverage_within_batches": max(
                (len(donors) + self.donors_per_class - 1) // self.donors_per_class
                for donors in self._class_donors.values()
            ),
            "coverage_policy": (
                "Shuffled per-class queues without replacement until each cycle ends; "
                "defer current-batch donors in renewed queues to prevent within-batch repeats. "
                "Every donor is visited before its next-cycle repeat."
            ),
            "group_selection_policy": "Uniform eligible cell_type/context group within each selected donor.",
        }

    def _draw_class_donors(self, label: int) -> list[str]:
        selected: list[str] = []
        while len(selected) < self.donors_per_class:
            if not self._queues[label]:
                shuffled = self._rng.permutation(self._class_donors[label]).tolist()
                current = set(selected)
                self._queues[label].extend(
                    [donor for donor in shuffled if donor not in current]
                    + [donor for donor in shuffled if donor in current]
                )
            donor = self._queues[label].popleft()
            if donor in selected:
                raise RuntimeError("classification donor queue repeated a donor within a batch")
            selected.append(donor)
        return selected

    def sample(self) -> dict[str, Any]:
        donors = [
            donor
            for label in range(self.num_classes)
            for donor in self._draw_class_donors(label)
        ]
        keys, rows = [], []
        for donor in donors:
            groups = self._donor_groups[donor]
            key = groups[int(self._rng.integers(len(groups)))]
            source = self._groups[key]
            keys.append(key)
            rows.append(self._rng.choice(
                source, size=min(self.cells_per_bag, len(source)), replace=False,
            ))
        return _pack_bags(self.readouts, self._metadata, keys, rows, self.cells_per_bag)


def iter_donor_bags(
    readouts: np.ndarray,
    metadata: pd.DataFrame,
    donor_ids: Sequence[Any],
    min_cells: int = 20,
    num_classes: int = 2,
) -> Iterator[dict[str, Any]]:
    """Yield every eligible held-out donor/type/context once, using all its cells.

    Each result is a single bag with shape ``[1, n_cells, n_features]`` and no
    sampling. Evaluation must aggregate contexts under their original donor IDs
    when reporting donor-level metrics. Large groups may be evaluated in cell
    chunks by the caller before taking their cell-count-weighted mean.
    """
    minimum = _positive_integer(min_cells, "min_cells")
    frame = _validated_metadata(metadata, num_classes)
    features = _validated_readouts(readouts, frame)
    donors = _donor_ids(donor_ids, "donor_ids")
    unknown = sorted(set(donors) - set(frame["donor_id"]))
    if unknown:
        raise ValueError(f"donor_ids contains unknown donor IDs: {unknown}")
    for key, rows in _group_indices(frame, donors, minimum).items():
        yield _pack_bags(features, frame, [key], [rows], len(rows))
