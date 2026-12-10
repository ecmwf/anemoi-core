# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Learned embeddings for categorical input variables (e.g. satellite report types).

A categorical variable is carried through the data pipeline as one raw-code channel
(the normaliser must pass it through unchanged) and replaced by a learned vector
inside the network. Index convention:

- ``MISSING`` (0): raw value 0.0 or NaN. 0.0 is the imputer fill and the
  forecast-phase zeroing of corrector inputs, so it means "no observation here".
- ``UNKNOWN`` (1): a non-zero code not in the vocabulary, or a known code replaced
  during training with probability ``unknown_prob``.
- known codes: ``2 .. K + 1`` in vocabulary list order. The list is append-only, so
  existing rows never move when a code is added.

``aliases`` send an unseen code to a known code's row, e.g. a successor satellite
that only appears after the training period to its predecessor in the same slot.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
from torch import nn

LOGGER = logging.getLogger(__name__)

# float32 represents every integer up to 2**24 exactly.
MAX_CODE = 2**24


class CategoricalEmbedding(nn.Module):
    """Map raw integer codes to learned embedding vectors.

    Parameters
    ----------
    codes : Sequence[int]
        Vocabulary of known codes. Order defines the embedding rows and must only
        ever be appended to.
    embedding_dim : int
        Width of each embedding vector.
    unknown_prob : float, optional
        Training-only probability of replacing a known code with ``UNKNOWN``. Drawn
        once per (batch sample, vocabulary entry) per forward call, so every cell of
        a sample carrying that code is replaced together. By default 0.0.
    name : str, optional
        Variable name, used in log messages.
    aliases : Mapping[int, int], optional
        ``{code: known_code}``: raw ``code`` uses ``known_code``'s row (and its
        ``unknown_prob`` draw). Keys must not be in ``codes``; values must be.
    """

    MISSING = 0
    UNKNOWN = 1

    def __init__(
        self,
        codes: Sequence[int],
        embedding_dim: int,
        unknown_prob: float = 0.0,
        name: str = "",
        aliases: Mapping[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        codes = validate_codes(codes)
        aliases = validate_aliases(aliases or {}, codes)
        if embedding_dim < 1:
            msg = f"embedding_dim must be positive, got {embedding_dim}."
            raise ValueError(msg)
        if not 0.0 <= unknown_prob < 1.0:
            msg = f"unknown_prob must be in [0, 1), got {unknown_prob}."
            raise ValueError(msg)

        codes_t = torch.as_tensor(codes, dtype=torch.long)
        order = torch.argsort(codes_t)
        # Persistent so a checkpoint records which vocabulary its rows belong to.
        self.register_buffer("codes", codes_t)
        self.register_buffer("sorted_codes", codes_t[order].to(torch.float32), persistent=False)
        self.register_buffer("perm", order, persistent=False)
        # Non-persistent: derived from the config like sorted_codes, so state dicts (and checkpoints
        # loaded into a model with or without aliases) are unchanged; a pickled model still carries them.
        if aliases:
            src = sorted(aliases)
            self.register_buffer("alias_src", torch.tensor(src, dtype=torch.float32), persistent=False)
            self.register_buffer(
                "alias_dst", torch.tensor([aliases[c] for c in src], dtype=torch.float32), persistent=False
            )
        else:
            self.alias_src = self.alias_dst = None
        self.unknown_prob = float(unknown_prob)
        self.embedding = nn.Embedding(len(codes) + 2, embedding_dim)
        self._checked_integer = False
        self._logged_unknown: set[int] = set()

    @property
    def num_codes(self) -> int:
        return self.codes.numel()

    @property
    def embedding_dim(self) -> int:
        return self.embedding.embedding_dim

    @property
    def aliases(self) -> dict[int, int]:
        src = getattr(self, "alias_src", None)  # absent in models pickled before aliases existed
        if src is None:
            return {}
        return dict(zip(src.long().tolist(), self.alias_dst.long().tolist()))

    def extra_repr(self) -> str:
        r = f"num_codes={self.num_codes}, embedding_dim={self.embedding_dim}, unknown_prob={self.unknown_prob}"
        return r + (f", aliases={self.aliases}" if self.aliases else "")

    def codes_to_index(self, raw: Tensor) -> Tensor:
        """Convert raw codes (float32/float64, any shape) to embedding row indices."""
        if raw.dtype not in (torch.float32, torch.float64):
            msg = (
                f"CategoricalEmbedding needs float32 or float64 codes, got {raw.dtype}. Half-precision "
                "types cannot represent large codes exactly; embed before casting."
            )
            raise TypeError(msg)
        r = torch.nan_to_num(raw, nan=0.0)
        rounded = r.round()
        # One device sync: always outside training, and on the first training call.
        if not self.training or not self._checked_integer:
            self._check_integer(r, rounded)
            self._checked_integer = True
        rounded = rounded.to(torch.float32)
        rounded = self._apply_aliases(rounded)

        pos = torch.searchsorted(self.sorted_codes, rounded).clamp(max=self.num_codes - 1)
        known = self.sorted_codes[pos] == rounded
        idx = torch.where(known, self.perm[pos] + 2, self.UNKNOWN)
        idx = torch.where(rounded == 0, self.MISSING, idx)
        if not self.training:
            self._log_unknown_codes(rounded[idx == self.UNKNOWN])
        return idx

    def _apply_aliases(self, rounded: Tensor) -> Tensor:
        src = getattr(self, "alias_src", None)
        if src is None:
            return rounded
        pos = torch.searchsorted(src, rounded).clamp(max=src.numel() - 1)
        return torch.where(src[pos] == rounded, self.alias_dst[pos], rounded)

    def _log_unknown_codes(self, codes: Tensor) -> None:
        """Log each out-of-vocabulary code once, the first time it is seen outside training."""
        new = sorted(set(codes.unique().long().tolist()) - self._logged_unknown)
        if new:
            self._logged_unknown.update(new)
            LOGGER.info("CategoricalEmbedding(%s): codes %s are not in the vocabulary, using UNKNOWN.", self.name, new)

    @staticmethod
    def _check_integer(r: Tensor, rounded: Tensor) -> None:
        bad = r != rounded
        if bool(bad.any()):
            sample = r[bad][:5].tolist()
            msg = (
                f"CategoricalEmbedding received non-integer codes, e.g. {sample}. One code per cell is "
                "required; check the dataset (gridding may mix codes) and that the normaliser for this "
                "variable is 'none'."
            )
            raise ValueError(msg)

    def _replace_with_unknown(self, idx: Tensor) -> Tensor:
        """Send each known code to ``UNKNOWN`` with probability ``unknown_prob`` per batch sample.

        The mask has shape ``(batch, K + 2)`` and never depends on the grid, so ranks
        sharing an RNG seed draw the same mask whatever their grid shard.
        """
        batch_size = idx.shape[0]
        mask = torch.rand(batch_size, self.num_codes + 2, device=idx.device) < self.unknown_prob
        mask[:, : self.UNKNOWN + 1] = False  # never replace MISSING (or UNKNOWN)
        flat = idx.reshape(batch_size, -1)
        flat = flat.masked_fill(torch.gather(mask, 1, flat), self.UNKNOWN)
        return flat.reshape(idx.shape)

    def forward(self, raw: Tensor) -> Tensor:
        """Embed raw codes of shape ``(batch, ...)`` to ``(batch, ..., embedding_dim)``."""
        idx = self.codes_to_index(raw)
        if self.training and self.unknown_prob > 0:
            idx = self._replace_with_unknown(idx)
        return self.embedding(idx)

    def extend_state_dict(self, state_dict: dict, prefix: str = "") -> None:
        """Pad a checkpoint whose vocabulary is a prefix of this one, in place.

        Rows for appended codes start as copies of the checkpoint's ``UNKNOWN`` row,
        which is what those codes were mapped to before. Any other vocabulary is left
        alone, so loading it fails on the shape mismatch as usual.
        """
        codes_key, weight_key = prefix + "codes", prefix + "embedding.weight"
        old_codes = state_dict.get(codes_key)
        old_weight = state_dict.get(weight_key)
        if old_codes is None or old_weight is None or old_codes.numel() >= self.num_codes:
            return
        n_old = old_codes.numel()
        if not torch.equal(old_codes.to(self.codes.device), self.codes[:n_old]):
            return
        n_new = self.num_codes - n_old
        pad = old_weight[self.UNKNOWN].unsqueeze(0).expand(n_new, -1)
        state_dict[weight_key] = torch.cat([old_weight, pad], dim=0)
        state_dict[codes_key] = self.codes.clone().to(old_codes.device)
        LOGGER.info("%s: extended vocabulary by %d code(s), initialised from UNKNOWN.", prefix, n_new)

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any) -> None:
        """Accept a checkpoint whose vocabulary is a prefix of this one (see :meth:`extend_state_dict`)."""
        self.extend_state_dict(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def extend_categorical_state_dict(model: nn.Module, state_dict: dict) -> None:
    """Pad every :class:`CategoricalEmbedding` entry of ``state_dict`` whose vocabulary grew, in place.

    For loaders that drop shape-mismatched keys before ``load_state_dict`` (e.g.
    transfer learning), which would otherwise discard the old rows and re-initialise
    the whole table. Call it before that filter.

    Parameters
    ----------
    model : nn.Module
        Module whose ``state_dict`` keys match ``state_dict``.
    state_dict : dict
        Checkpoint state dict, modified in place.
    """
    for name, module in model.named_modules():
        if isinstance(module, CategoricalEmbedding):
            module.extend_state_dict(state_dict, f"{name}." if name else "")


def validate_codes(codes: Sequence[int]) -> list[int]:
    """Check a vocabulary: non-empty, unique, non-zero integers exactly representable in float32."""
    codes = list(codes)
    if not codes:
        msg = "A categorical vocabulary needs at least one code."
        raise ValueError(msg)
    as_int = []
    for code in codes:
        if isinstance(code, bool) or float(code) != int(code):
            msg = f"Categorical codes must be integers, got {code!r}."
            raise ValueError(msg)
        as_int.append(int(code))
    if 0 in as_int:
        msg = "Code 0 is reserved for MISSING and cannot be in the vocabulary."
        raise ValueError(msg)
    if any(abs(c) >= MAX_CODE for c in as_int):
        msg = f"Categorical codes must have |code| < 2**24 to be exact in float32, got {max(as_int, key=abs)}."
        raise ValueError(msg)
    duplicates = sorted({c for c in as_int if as_int.count(c) > 1})
    if duplicates:
        msg = f"Duplicate categorical codes: {duplicates}."
        raise ValueError(msg)
    return as_int


def validate_aliases(aliases: Mapping[Any, Any], codes: Sequence[int]) -> dict[int, int]:
    """Check ``{code: known_code}`` aliases against a validated vocabulary ``codes``."""
    out: dict[int, int] = {}
    for src, dst in aliases.items():
        for c in (src, dst):
            if isinstance(c, bool) or float(c) != int(c):
                msg = f"Categorical aliases must map integers to integers, got {src!r}: {dst!r}."
                raise ValueError(msg)
        src, dst = int(src), int(dst)
        if src == 0 or abs(src) >= MAX_CODE:
            msg = f"Alias source {src} must be non-zero with |code| < 2**24."
            raise ValueError(msg)
        if src in codes:
            msg = f"Alias source {src} is already in the vocabulary: it has its own row."
            raise ValueError(msg)
        if dst not in codes:
            msg = f"Alias target {dst} (for {src}) is not in the vocabulary."
            raise ValueError(msg)
        out[src] = dst
    return out


def build_categorical_embeddings(
    specs: Mapping[str, Mapping[str, Any]],
    *,
    embedding_dim: int | None = None,
    unknown_prob: float | None = None,
) -> nn.ModuleDict:
    """Build a ``ModuleDict`` of :class:`CategoricalEmbedding` keyed by variable name.

    Parameters
    ----------
    specs : Mapping[str, Mapping[str, Any]]
        ``{variable: {codes: [...], embedding_dim: int, unknown_prob: float, aliases: {code: code}}}``.
    embedding_dim, unknown_prob : optional
        Overrides applied to every variable (e.g. the corrector's own settings).

    Returns
    -------
    nn.ModuleDict
        One embedding per variable, in ``specs`` order.
    """
    embeddings = nn.ModuleDict()
    for name, spec in specs.items():
        dim = embedding_dim if embedding_dim is not None else spec.get("embedding_dim", 8)
        prob = unknown_prob if unknown_prob is not None else spec.get("unknown_prob", 0.0)
        aliases = {int(k): int(v) for k, v in (spec.get("aliases") or {}).items()}
        embeddings[name] = CategoricalEmbedding(list(spec["codes"]), int(dim), float(prob), name=name, aliases=aliases)
    return embeddings


def check_categorical_preprocessing(
    dataset_name: str,
    variables: Sequence[str],
    processors: nn.Module,
    data_indices: Any,
) -> None:
    """Check that the pre-processors hand raw codes to the embeddings.

    Raises if a normaliser rescales a categorical variable (it must be in the
    normaliser's ``none`` list). Warns if an ``InputOnlyImputer`` fills it with
    anything other than 0.0, which is what marks a cell as MISSING.

    Parameters
    ----------
    dataset_name : str
        Dataset name, for messages.
    variables : Sequence[str]
        Categorical variable names.
    processors : nn.Module
        The dataset's pre-processors (``Processors``).
    data_indices : Any
        The dataset's ``IndexCollection``.
    """
    name_to_index = data_indices.data.input.name_to_index
    for processor_name, processor in getattr(processors, "processors", {}).items():
        norm_mul = getattr(processor, "_norm_mul", None)
        norm_add = getattr(processor, "_norm_add", None)
        if norm_mul is not None and norm_add is not None:
            rescaled = [v for v in variables if norm_mul[name_to_index[v]] != 1.0 or norm_add[name_to_index[v]] != 0.0]
            if rescaled:
                msg = (
                    f"Dataset '{dataset_name}': categorical variables {rescaled} are rescaled by the "
                    f"'{processor_name}' processor. Add them to its `none` list so raw codes reach the embedding."
                )
                raise ValueError(msg)

        fill = getattr(processor, "imputation_values_training", None)
        if fill is not None:
            other = [v for v in variables if not (torch.isnan(fill[name_to_index[v]]) or fill[name_to_index[v]] == 0.0)]
            if other:
                LOGGER.warning(
                    "Dataset '%s': imputer '%s' fills categorical variables %s with a non-zero value, "
                    "so imputed cells look like a real code instead of MISSING. Set their imputer value to 0.0.",
                    dataset_name,
                    processor_name,
                    other,
                )
