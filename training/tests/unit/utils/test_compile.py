# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from anemoi.training.diagnostics.callbacks.compile import CompileCache
from anemoi.training.utils.compile import configure_compile_cache_environment
from anemoi.training.utils.compile import load_compile_cache
from anemoi.training.utils.compile import save_compile_cache
from anemoi.training.utils.compile import subset_tensor


def _compile_cache_test_function(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(x) * 2 + x


def test_subset_tensor_none_returns_input() -> None:
    x = torch.arange(24).reshape(2, 3, 4)

    out, subset_index, subset_dim = subset_tensor(x, None)

    assert out is x
    assert subset_index is None
    assert subset_dim is None


def test_subset_tensor_ellipsis_only_returns_input() -> None:
    x = torch.arange(24).reshape(2, 3, 4)

    out, subset_index, subset_dim = subset_tensor(x, (Ellipsis,))

    assert out is x
    assert subset_index is None
    assert subset_dim is None


def test_subset_tensor_tuple_indices_select_first_dimension() -> None:
    x = torch.arange(24).reshape(3, 2, 4)

    out, subset_index, subset_dim = subset_tensor(x, (2, 0))

    expected_index = torch.tensor([2, 0], dtype=torch.long)

    torch.testing.assert_close(out, torch.index_select(x, dim=0, index=expected_index))
    torch.testing.assert_close(subset_index, expected_index)
    assert subset_dim == 0


def test_subset_tensor_list_indices_select_first_dimension() -> None:
    x = torch.arange(24).reshape(3, 2, 4)

    out, subset_index, subset_dim = subset_tensor(x, [2, 0])
    expected_index = torch.tensor([2, 0], dtype=torch.long)

    torch.testing.assert_close(out, torch.index_select(x, dim=0, index=expected_index))
    torch.testing.assert_close(subset_index, expected_index)
    assert subset_dim == 0


def test_subset_tensor_ellipsis_selects_last_dimension() -> None:
    x = torch.arange(24).reshape(2, 3, 4)

    out, subset_index, subset_dim = subset_tensor(x, (Ellipsis, [3, 1]))
    expected_index = torch.tensor([3, 1], dtype=torch.long)

    torch.testing.assert_close(out, torch.index_select(x, dim=-1, index=expected_index))
    torch.testing.assert_close(subset_index, expected_index)
    assert subset_dim == -1


def test_subset_tensor_tensor_indices_are_moved_to_input_device_and_long_dtype() -> None:
    x = torch.arange(24).reshape(2, 3, 4)
    input_index = torch.tensor([3, 0], dtype=torch.int32)

    out, subset_index, subset_dim = subset_tensor(x, (Ellipsis, input_index))
    expected_index = input_index.to(device=x.device, dtype=torch.long)

    torch.testing.assert_close(out, torch.index_select(x, dim=-1, index=expected_index))
    assert subset_index is not None
    assert subset_index.device == x.device
    assert subset_index.dtype == torch.long
    torch.testing.assert_close(subset_index, expected_index)
    assert subset_dim == -1


def test_compile_cache_dir_uses_tmpdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make sure that the inductor cache goes to $TMPDIR if TORCHINDUCTOR_CACHE_DIR is not set."""
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    configure_compile_cache_environment()
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(tmp_path / "anemoi_compile_cache")


def test_compile_cache_dir_keeps_user_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make sure that a TORCHINDUCTOR_CACHE_DIR from the user does not change, also without TMPDIR."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "user"))
    monkeypatch.delenv("TMPDIR", raising=False)
    configure_compile_cache_environment()
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(tmp_path / "user")


def test_load_compile_cache_missing_file_does_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "cache"))
    load_compile_cache(str(tmp_path / "does_not_exist.pt"))
    load_compile_cache(None)


def test_compile_cache_save_and_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Save compile artifacts from cache directory A and load them into directory B."""
    cache_file = tmp_path / "compile_cache.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.linspace(-1, 1, 128, device=device)
    expected = _compile_cache_test_function(x)

    torch._dynamo.reset()
    try:
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "cache_a"))
        compiled_from_a = torch.compile(_compile_cache_test_function, fullgraph=True, dynamic=False)
        torch.testing.assert_close(compiled_from_a(x), expected)
        save_compile_cache(str(cache_file))
        assert cache_file.is_file()

        # Clear the in-memory dynamo cache, then load the artifacts into a different cache directory.
        torch._dynamo.reset()
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "cache_b"))
        load_compile_cache(str(cache_file))

        compiled_from_b = torch.compile(_compile_cache_test_function, fullgraph=True, dynamic=False)
        torch.testing.assert_close(compiled_from_b(x), expected)
    finally:
        torch._dynamo.reset()


def test_compile_cache_callback_loads_once_and_saves_once(mocker: MagicMock) -> None:
    """Make sure that the callback loads in setup, and saves one time for training and one time for validation."""
    load = mocker.patch("anemoi.training.diagnostics.callbacks.compile.load_compile_cache")
    save = mocker.patch("anemoi.training.diagnostics.callbacks.compile.save_compile_cache")
    callback = CompileCache("cache.pt", save_after_steps=2)
    trainer = MagicMock(sanity_checking=False)

    callback.setup(trainer, None, "fit")
    load.assert_called_once_with("cache.pt")

    for step in range(5):
        trainer.global_step = step
        callback.on_train_batch_start(trainer, None, None, step)
    assert save.call_count == 1

    for _epoch in range(2):
        for batch_idx in range(5):
            callback.on_validation_batch_start(trainer, None, None, batch_idx)
    assert save.call_count == 2

    trainer.sanity_checking = True
    callback._saved_after_validation = False
    callback.on_validation_batch_start(trainer, None, None, 2)
    assert save.call_count == 2
