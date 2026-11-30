# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import importlib

import pytest
import torch
from omegaconf import OmegaConf

migration = importlib.import_module("anemoi.models.migrations.scripts.1795081699_remove_transformer_attention_options")

OPTIONS_OFF = {"softcap": 0.0, "use_alibi_slopes": False, "use_rotary_embeddings": False}


def _transformer(**options) -> dict:
    return {"num_heads": 16, "attention_implementation": "triton_attention", **OPTIONS_OFF, **options}


def _checkpoint(model: dict) -> dict:
    return {
        "hyper_parameters": {"config": OmegaConf.create({"model": model})},
        "state_dict": {"model.model.processor.proc.0.weight": torch.ones(2)},
    }


def _coder(**options) -> dict:
    """A per-dataset encoder or decoder entry, with the attention settings in its mapper."""
    return {"source_datasets": ["era5"], "mapper": _transformer(**options)}


def test_options_are_removed_from_processor_and_mappers() -> None:
    checkpoint = _checkpoint(
        {
            "processor": _transformer(),
            "encoders": {"era5": _coder(), "obs": _coder()},
            "decoders": {"era5": _coder()},
        }
    )
    state_dict = dict(checkpoint["state_dict"])

    migration.migrate(checkpoint)

    model = checkpoint["hyper_parameters"]["config"].model
    mappers = (model.encoders.era5.mapper, model.encoders.obs.mapper, model.decoders.era5.mapper)
    for section in (model.processor, *mappers):
        assert set(section) == {"num_heads", "attention_implementation"}
    assert model.encoders.era5.source_datasets == ["era5"]
    assert checkpoint["state_dict"] == state_dict


def test_options_are_removed_from_a_struct_mode_config() -> None:
    checkpoint = _checkpoint({"processor": _transformer(), "encoders": {"era5": _coder()}})
    OmegaConf.set_struct(checkpoint["hyper_parameters"]["config"], True)

    migration.migrate(checkpoint)

    model = checkpoint["hyper_parameters"]["config"].model
    for section in (model.processor, model.encoders.era5.mapper):
        assert set(section) == {"num_heads", "attention_implementation"}
    assert OmegaConf.is_struct(checkpoint["hyper_parameters"]["config"])


def test_options_are_removed_from_single_encoder_and_decoder() -> None:
    checkpoint = _checkpoint({"processor": _transformer(), "encoder": _transformer(), "decoder": _transformer()})

    migration.migrate(checkpoint)

    model = checkpoint["hyper_parameters"]["config"].model
    for section in (model.processor, model.encoder, model.decoder):
        assert not set(section) & set(migration.REMOVED_OPTIONS)


def test_options_are_removed_from_hierarchical_level_mappers() -> None:
    checkpoint = _checkpoint(
        {"processor": _transformer(), "upscale_mapper": _transformer(), "downscale_mapper": _transformer()}
    )

    migration.migrate(checkpoint)

    model = checkpoint["hyper_parameters"]["config"].model
    for section in (model.upscale_mapper, model.downscale_mapper):
        assert not set(section) & set(migration.REMOVED_OPTIONS)


def test_configs_without_the_options_are_unchanged() -> None:
    model = {
        "processor": {"num_layers": 16, "mlp_hidden_ratio": 4},
        "encoders": {"era5": {"source_datasets": ["era5"], "mapper": {"trainable_size": 8}}},
    }
    checkpoint = _checkpoint(model)

    migration.migrate(checkpoint)

    assert OmegaConf.to_container(checkpoint["hyper_parameters"]["config"].model) == model


@pytest.mark.parametrize(
    ("option", "value"), [("softcap", 30.0), ("use_alibi_slopes", True), ("use_rotary_embeddings", True)]
)
def test_checkpoints_trained_with_an_option_switched_on_are_refused(option, value) -> None:
    checkpoint = _checkpoint({"processor": _transformer(), "encoders": {"era5": _coder(**{option: value})}})

    with pytest.raises(ValueError, match=f"model.encoders.era5.mapper.{option}"):
        migration.migrate(checkpoint)
