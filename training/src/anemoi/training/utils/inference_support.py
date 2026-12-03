# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Configurations that train, but that anemoi-inference cannot run, rejected before training starts."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence


def check_inference_support(tendency_reference: Mapping[str, str], inputs: Mapping[str, Sequence[str]]) -> None:
    """Reject a dataset with a tendency reference from another dataset and no input variables.

    The model handles such a dataset, but anemoi-inference reads a dataset's grid from its inputs.
    """
    without_inputs = sorted(
        target for target, reference in tendency_reference.items() if reference != target and not inputs.get(target)
    )
    if without_inputs:
        msg = (
            f"Datasets {without_inputs} take their tendency reference from another dataset and have no input "
            "variables (data.datasets.<name>.forcing is empty). This is not supported: training would work, but "
            "anemoi-inference cannot run such a checkpoint, as it reads a dataset's grid from its inputs. Add a "
            "forcing (e.g. lsm or the sin/cos of latitude and longitude). If you would like to run a training "
            "without forcings, this will need a fix in anemoi-inference."
        )
        raise NotImplementedError(msg)
