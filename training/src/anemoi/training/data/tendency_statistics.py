# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

TENDENCY_STATISTICS_KEYS = ("mean", "minimum", "maximum", "stdev")


def load_tendency_statistics(path: str, variables: list[str]) -> dict[str, np.ndarray]:
    """Load the normalisation statistics of a dataset's tendencies from an ``.npz`` file.

    A tendency is a predicted variable minus its reference from another dataset (for example a
    high-resolution field minus the projected low-resolution one). The model normalises it with these
    statistics, the same for every output step.

    Parameters
    ----------
    path : str
        Path to an ``.npz`` file with ``mean``, ``minimum``, ``maximum`` and ``stdev`` entries, each a
        0-d object array holding a ``{variable_name: float}`` mapping.
    variables : list[str]
        The dataset's variables, in the order of its full variable index.

    Returns
    -------
    dict[str, np.ndarray]
        ``{"mean": ..., "minimum": ..., "maximum": ..., "stdev": ...}``, each of shape
        ``(len(variables),)`` and ordered like ``variables``. A variable without an entry in the file
        gets NaN: the model checks that the variables it learns as tendencies have finite values.
    """
    with np.load(path, allow_pickle=True) as npz:
        missing_keys = [key for key in TENDENCY_STATISTICS_KEYS if key not in npz.files]
        if missing_keys:
            msg = f"Tendency statistics in {path} lack the entries {missing_keys}."
            raise KeyError(msg)
        stats_by_name = {key: npz[key].item() for key in TENDENCY_STATISTICS_KEYS}

    return {
        key: np.array([stats_by_name[key].get(variable, np.nan) for variable in variables], dtype=np.float64)
        for key in TENDENCY_STATISTICS_KEYS
    }


def check_tendency_reference(
    tendency_reference: Mapping[str, str],
    tendency_statistics_files: Mapping[str, str | None],
    forcings: Mapping[str, Sequence[str]],
) -> None:
    """Check ``model.tendency_reference`` against the configured datasets.

    This ensures that all referenced datasets exist and that datasets with a reference from another
    dataset have a corresponding tendency statistics file and at least one forcing.
    """
    datasets = list(tendency_statistics_files)
    unknown = sorted({*tendency_reference, *tendency_reference.values()} - set(datasets))
    if unknown:
        msg = f"model.tendency_reference names {unknown}, which are not datasets of data.datasets ({datasets})."
        raise ValueError(msg)
    other_references = {target: reference for target, reference in tendency_reference.items() if reference != target}
    without_file = sorted(target for target in other_references if tendency_statistics_files[target] is None)
    if without_file:
        msg = (
            f"Datasets {without_file} take their tendency reference from another dataset "
            "(model.tendency_reference) and need data.datasets.<name>.tendency_statistics_file."
        )
        raise ValueError(msg)
    # Such a dataset has no prognostics (the model rejects them), so its forcings are its only inputs.
    without_inputs = sorted(target for target in other_references if not forcings.get(target))
    if without_inputs:
        msg = (
            f"Datasets {without_inputs} take their tendency reference from another dataset and have no input "
            "variables (data.datasets.<name>.forcing is empty). This is not supported: training would work, but "
            "anemoi-inference cannot run such a checkpoint, as it reads a dataset's grid from its inputs. Add a "
            "forcing (e.g. lsm or the sin/cos of latitude and longitude). If you would like to run a training "
            "without forcings, this will need a fix in anemoi-inference."
        )
        raise NotImplementedError(msg)
