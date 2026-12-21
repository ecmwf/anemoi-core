# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import itertools
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence

import numpy as np
from rich.console import Console
from rich.tree import Tree
from torch.utils.data import ConcatDataset, Dataset, Sampler
from torchdata.stateful_dataloader.sampler import BatchSampler, StatefulDistributedSampler

from anemoi.models.models.base import DatasetFusingStrategy
from anemoi.training.data.multidataset import MixedFrequencyDataset, MultiDataset
from anemoi.training.data.readers import DataReader
from anemoi.training.data.relative_time_indices import (
    compute_model_relative_date_indices,
    compute_relative_date_indices,
)
from anemoi.training.tasks.base import BaseTask
from anemoi.training.utils.seeding import SeedContext, derive_seed
from anemoi.training.utils.time_indices import TimeIndices
from anemoi.training.utils.variables_metadata import (
    check_datasets_variables_compatibility,
    check_datasets_variables_order,
)
from anemoi.utils.dates import frequency_to_timedelta


class DataLoadingPolicy(ABC):
    """Builds the dataset and batch sampler consumed by one dataloader stage.

    A policy owns both the dataset layout (e.g. one synchronized dataset vs.
    several independently indexed ones) and the batch sampler that orders, shards
    and batches its samples, so the two always stay consistent with each other.
    """

    def relative_date_indices(
        self,
        task: BaseTask,
        data_readers: dict[str, DataReader],
        *,
        mode: str,
    ) -> dict[str, list[int]]:
        """Return the reader-native time indices required by the task."""
        return compute_relative_date_indices(task, data_readers, mode=mode)

    @abstractmethod
    def build_dataset(
        self,
        data_readers: dict[str, DataReader],
        relative_date_indices: dict[str, TimeIndices],
        *,
        fake_dataloading: bool = False,
    ) -> Dataset:
        """Build the dataset for one dataloader stage.

        Parameters
        ----------
        data_readers : dict[str, DataReader]
            Dictionary mapping dataset names to their data readers.
        relative_date_indices : dict[str, TimeIndices]
            Precomputed relative date indices for each data reader.
        fake_dataloading : bool, optional
            Load one real sample and reuse it for subsequent accesses, by default False.

        Returns
        -------
        Dataset
            Map-style dataset that returns one sample for each index.
        """

    @abstractmethod
    def build_batch_sampler(
        self,
        dataset: Dataset,
        *,
        num_replicas: int,
        rank: int,
        shuffle: bool,
        seed: int,
        batch_size: int,
        drop_last: bool,
    ) -> BatchSampler:
        """Build the batch sampler that orders, shards and batches the dataset's samples.

        The returned batch sampler must meet two conditions:

        * Its ``sampler`` attribute has a ``set_epoch(epoch)`` method that selects
          the shuffle of an epoch. The datamodule calls it when it builds a
          dataloader, and Lightning calls it at the start of every epoch.
        * Its batches depend only on the seed and the epoch. A resumed run restores
          the position saved by torchdata's stateful ``BatchSampler``, or, if the
          batch sampler keeps no state, replays the batches of the epoch and skips
          the ones already trained on. Both give the same remaining batches only if
          the order is reproducible.

        Parameters
        ----------
        dataset : Dataset
            Dataset built by :meth:`build_dataset` for the same stage.
        num_replicas : int
            Number of sample groups the dataset is split across.
        rank : int
            Sample group this batch sampler produces batches for.
        shuffle : bool
            Shuffle the samples.
        seed : int
            Seed for the shuffle, shared by every rank of a sample group.
        batch_size : int
            Number of samples per batch.
        drop_last : bool
            Drop the remaining samples if they don't divide evenly across sample groups.

        Returns
        -------
        BatchSampler
            Batch sampler that hands out lists of sample indices for this sample group.
        """

    def check_dataset_compatibility(self, dataset: Dataset, **options: object) -> None:
        """Check compatibility requirements specific to this loading policy."""
        del dataset, options

    def co_loaded_datasets(self, dataset_names: Sequence[str]) -> list[frozenset[str]]:
        """Groups of datasets that can appear together in one batch.

        The default assumes every dataset can share a batch with every other, which is the
        strictest answer for checks that depend on it; policies that split datasets across
        batches override it.

        Parameters
        ----------
        dataset_names : Sequence[str]
            Names of the datasets this policy loads.

        Returns
        -------
        list[frozenset[str]]
            Every batch holds datasets from a single group.
        """
        return [frozenset(dataset_names)]

    def check_encoder_fusion(self, encoders: Mapping[str, Mapping], dataset_names: Sequence[str]) -> None:
        """Check that each encoder gets the source datasets its fusing strategy can encode together.

        An encoder with ``dataset_fusing_strategy: "none"`` does not fuse, so it may list several
        ``source_datasets`` only if no batch holds more than one of them (e.g. multi-domain
        training). A ``"concat_channels"`` encoder concatenates the channels of its source datasets
        node by node, so a batch that holds one of them must hold all of them. The model enforces both
        per batch; this check catches them before the model is built.

        Parameters
        ----------
        encoders : Mapping[str, Mapping]
            The ``model.encoders`` config, keyed by encoder name.
        dataset_names : Sequence[str]
            Names of the datasets this policy loads.

        Raises
        ------
        ValueError
            If a batch can hold two or more source datasets of a 'none' encoder, or only some of the
            source datasets of a 'concat_channels' encoder.
        """
        groups = self.co_loaded_datasets(dataset_names)
        for encoder_name, encoder_config in encoders.items():
            strategy = encoder_config.get("dataset_fusing_strategy", DatasetFusingStrategy.NONE)
            sources = list(encoder_config.get("source_datasets", []))
            if strategy == DatasetFusingStrategy.CONCAT_CHANNELS:
                for group in groups:
                    missing = [name for name in sources if name not in group]
                    if missing and len(missing) < len(sources):
                        msg = (
                            f"Encoder '{encoder_name}' has dataset_fusing_strategy 'concat_channels', which "
                            f"concatenates the channels of its source datasets {sources} node by node, so every "
                            "batch must hold all of them; with "
                            f"{type(self).__name__} a batch of {sorted(group)} lacks {missing}."
                        )
                        raise ValueError(msg)
                continue
            if strategy != DatasetFusingStrategy.NONE:
                continue
            for group in groups:
                together = [name for name in sources if name in group]
                if len(together) > 1:
                    msg = (
                        f"Encoder '{encoder_name}' has dataset_fusing_strategy 'none', but with "
                        f"{type(self).__name__} its source datasets {together} are loaded into the same "
                        "batch. 'none' does not fuse: it encodes one source dataset per batch, so several "
                        "source_datasets are only valid when the loading policy puts them in separate "
                        "batches (e.g. MultiDomainLoadingPolicy).\n"
                        "    To encode them together, set\n"
                        f"        model.encoders.{encoder_name}.dataset_fusing_strategy: 'sequential'\n"
                        f"    with a model.encoders.{encoder_name}.node_embedder block, or give them separate encoders."
                    )
                    raise ValueError(msg)


class SynchronizedLoadingPolicy(DataLoadingPolicy):
    """Default policy: one synchronized dataset and a distributed sampler split into batches.

    Every sample contains data from every reader, and the samplers of a sample
    group all hand out the same indices in the same (shuffled) order.
    """

    def build_dataset(
        self,
        data_readers: dict[str, DataReader],
        relative_date_indices: dict[str, TimeIndices],
        *,
        fake_dataloading: bool = False,
    ) -> MultiDataset:
        return MultiDataset(
            data_readers=data_readers,
            relative_date_indices=relative_date_indices,
            fake_dataloading=fake_dataloading,
        )

    def build_batch_sampler(
        self,
        dataset: Dataset,
        *,
        num_replicas: int,
        rank: int,
        shuffle: bool,
        seed: int,
        batch_size: int,
        drop_last: bool,
    ) -> BatchSampler:
        sampler = StatefulDistributedSampler(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
        # drop_last in StatefulDistributedSampler shards the dataset evenly across sample groups;
        # the BatchSampler wrapping it only groups a group's own share into batches, and should
        # always keep its last, possibly incomplete, batch.
        return BatchSampler(sampler, batch_size=batch_size, drop_last=False)


class MixedFrequencyLoadingPolicy(SynchronizedLoadingPolicy):
    """Synchronize readers with different native frequencies on a shared model grid."""

    def __init__(self, frequency: str, tolerance: str | None = None) -> None:
        self.frequency = frequency_to_timedelta(frequency)
        self.tolerance = None if tolerance is None else frequency_to_timedelta(tolerance)

    def relative_date_indices(
        self,
        task: BaseTask,
        data_readers: dict[str, DataReader],
        *,
        mode: str,
    ) -> list[int]:
        del data_readers
        return compute_model_relative_date_indices(task, self.frequency, mode=mode)

    def build_dataset(
        self,
        data_readers: dict[str, DataReader],
        relative_date_indices: list[int],
        *,
        fake_dataloading: bool = False,
    ) -> MixedFrequencyDataset:
        return MixedFrequencyDataset(
            data_readers=data_readers,
            relative_date_indices=relative_date_indices,
            frequency=self.frequency,
            tolerance=self.tolerance,
            fake_dataloading=fake_dataloading,
        )


class MultiDomainDataset(ConcatDataset):
    """Concatenated domains, each a :class:`MultiDataset`, exposing the dataset metadata used by Anemoi.

    Every domain reads its own datasets, so the per-dataset properties below are the union of the
    domains' readers, the same mappings a single :class:`MultiDataset` over all readers would give.
    """

    def __init__(self, datasets: list[MultiDataset]) -> None:
        super().__init__(datasets)
        self.data_readers = {name: reader for dataset in datasets for name, reader in dataset.data_readers.items()}
        self.dataset_names = list(self.data_readers)

    def _collect(self, attr_name: str) -> dict:
        return {name: getattr(reader, attr_name) for name, reader in self.data_readers.items()}

    @property
    def statistics(self) -> dict:
        return self._collect("statistics")

    @property
    def metadata(self) -> dict:
        return self._collect("metadata")

    @property
    def supporting_arrays(self) -> dict:
        return self._collect("supporting_arrays")

    @property
    def data(self) -> dict:
        return self._collect("data")

    @property
    def variables(self) -> dict[str, list[str]]:
        return self._collect("variables")

    @property
    def name_to_index(self) -> dict:
        return self._collect("name_to_index")

    @property
    def resolution(self) -> dict[str, str]:
        return self._collect("resolution")

    def set_relative_date_indices(self, relative_date_indices: dict[str, TimeIndices]) -> None:
        for dataset in self.datasets:
            dataset.set_relative_date_indices(
                {name: relative_date_indices[name] for name in dataset.data_readers},
            )
        self.cumulative_sizes = self.cumsum(self.datasets)

    def set_reader_group_info(self, reader_group_rank: int, reader_group_size: int) -> None:
        for dataset in self.datasets:
            dataset.set_reader_group_info(reader_group_rank, reader_group_size)

    def __repr__(self) -> str:
        console = Console(record=True, width=120)
        with console.capture() as capture:
            console.print(self.tree())
        return capture.get()

    def tree(self) -> Tree:
        tree = Tree(self.__class__.__name__)
        for dataset in self.datasets:
            tree.add(dataset.tree())
        return tree


class MultiDomainLoadingPolicy(DataLoadingPolicy):
    """Each sample comes from exactly one domain; batches are domain-homogeneous."""

    def build_dataset(
        self,
        data_readers: dict[str, DataReader],
        relative_date_indices: dict[str, TimeIndices],
        *,
        fake_dataloading: bool = False,
    ) -> ConcatDataset:
        domains = [
            MultiDataset(
                {name: reader},
                {name: relative_date_indices[name]},
                fake_dataloading=fake_dataloading,
            )
            for name, reader in data_readers.items()
        ]
        return MultiDomainDataset(domains)

    def build_batch_sampler(
        self,
        dataset: ConcatDataset,
        *,
        num_replicas: int,
        rank: int,
        shuffle: bool,
        seed: int,
        batch_size: int,
        drop_last: bool,
    ) -> "MultiDomainBatchSampler":
        return MultiDomainBatchSampler(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            batch_size=batch_size,
            drop_last=drop_last,
        )

    def co_loaded_datasets(self, dataset_names: Sequence[str]) -> list[frozenset[str]]:
        """Each dataset is its own domain, and batches never mix domains."""
        return [frozenset({name}) for name in dataset_names]

    def check_dataset_compatibility(self, dataset: MultiDomainDataset, **options: object) -> None:
        check_datasets_variables_order(dataset.name_to_index)
        check_datasets_variables_compatibility(
            {name: data.typed_variables for name, data in dataset.data.items()},
            **options,
        )


class MultiDomainBatchSampler(Sampler[list[int]]):
    """Randomly interleave whole, domain-homogeneous batches of independently sampled domains.

    The domain order is a shuffle of every domain's batches that depends only on the seed and the
    epoch, so all ranks visit the same domain at each step.
    """

    def __init__(
        self,
        dataset: ConcatDataset,
        *,
        num_replicas: int,
        rank: int,
        shuffle: bool,
        seed: int,
        batch_size: int,
        drop_last: bool,
    ) -> None:
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self._epoch = 0
        self._domain_offsets = [0, *dataset.cumulative_sizes[:-1]]
        self._domain_samplers = [
            StatefulDistributedSampler(
                domain,
                num_replicas=num_replicas,
                rank=rank,
                shuffle=shuffle,
                seed=derive_seed(seed, SeedContext.DATALOADER, domain_index),
                drop_last=drop_last,
            )
            for domain_index, domain in enumerate(dataset.datasets)
        ]
        self._batches_yielded = 0
        self._next_batches_yielded = 0

    def _domain_order(self) -> list[int]:
        """Domain of each batch of the epoch, shuffled reproducibly from the seed and the epoch."""
        order = np.repeat(np.arange(len(self._domain_samplers)), self._domain_batch_counts())
        if self.shuffle:
            np.random.default_rng([self.seed, self._epoch]).shuffle(order)
        return order.tolist()

    def _domain_batch_counts(self) -> list[int]:
        return [-(-len(sampler) // self.batch_size) for sampler in self._domain_samplers]

    def __iter__(self) -> Iterator[list[int]]:
        # Resume position from load_state_dict applies to the first iteration only; an iteration
        # abandoned part-way (like in sanity validation) must not leak its position into the next one.
        self._batches_yielded = self._next_batches_yielded
        self._next_batches_yielded = 0
        domain_order = self._domain_order()
        # The domain samplers only reset their own position when first iterated, so a domain not yet
        # visited in this epoch would report the previous epoch's. Derive each position from the batch count.
        consumed = Counter(domain_order[: self._batches_yielded])
        for domain_index, sampler in enumerate(self._domain_samplers):
            sampler.next_yielded = min(consumed[domain_index] * self.batch_size, len(sampler))
        domain_batches = [
            iter(BatchSampler(sampler, batch_size=self.batch_size, drop_last=False))
            for sampler in self._domain_samplers
        ]
        for domain_index in domain_order[self._batches_yielded :]:
            local_batch = next(domain_batches[domain_index])
            self._batches_yielded += 1
            offset = self._domain_offsets[domain_index]
            yield [offset + index for index in local_batch]
        self._batches_yielded = 0

    def __len__(self) -> int:
        return sum(self._domain_batch_counts())

    def set_epoch(self, epoch: int) -> None:
        for sampler in self._domain_samplers:
            sampler.set_epoch(epoch)
        self._epoch = epoch

    def state_dict(self) -> dict:
        return {
            "domain_samplers": [sampler.state_dict() for sampler in self._domain_samplers],
            "batches_yielded": self._batches_yielded,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        for sampler, sampler_state in zip(
            self._domain_samplers,
            state_dict["domain_samplers"],
            strict=True,
        ):
            sampler.load_state_dict(sampler_state)
        self._batches_yielded = self._next_batches_yielded = state_dict["batches_yielded"]

    @property
    def sampler(self) -> "MultiDomainBatchSampler":
        """Expose the epoch setter under the same interface as torchdata's BatchSampler."""
        return self


class GroupedMultiDomainLoadingPolicy(MultiDomainLoadingPolicy):
    """Multi-domain loading where each sample combines one dataset from every group.

    ``dataset_groups`` lists groups of interchangeable datasets, e.g. ``[[era5, cerra], [land]]``
    feeds either era5 or cerra to one part of the sample and always land to another. Every combination
    that takes one dataset per group becomes a synchronized MultiDataset (here ``(era5, land)`` and
    ``(cerra, land)``), and batches are drawn from one combination at a time as in
    :class:`MultiDomainLoadingPolicy`.
    """

    def __init__(self, dataset_groups: Sequence[Sequence[str] | str], combination: str = "product") -> None:
        if isinstance(dataset_groups, str):
            self.dataset_groups = [[dataset_groups]]
        elif isinstance(dataset_groups, Sequence):
            if all(isinstance(group, str) for group in dataset_groups):
                self.dataset_groups = [list(dataset_groups)]
            else:
                self.dataset_groups = [[group] if isinstance(group, str) else list(group) for group in dataset_groups]
        else:
            msg = f"Dataset_groups must be a sequence of sequences or a string, got {type(dataset_groups)}."
            raise TypeError(msg)
        if not all(self.dataset_groups):
            msg = f"Dataset_groups must not contain an empty group, got {self.dataset_groups}."
            raise ValueError(msg)
        group_counts = Counter(name for group in self.dataset_groups for name in set(group))
        if duplicates := sorted(name for name, count in group_counts.items() if count > 1):
            msg = f"Datasets must belong to a single group, but {duplicates} appear in more than one group."
            raise ValueError(msg)
        if combination == "product":
            repeated = sorted(
                {name for group in self.dataset_groups for name, count in Counter(group).items() if count > 1},
            )
            if repeated:
                msg = f"Datasets must not repeat within a group for combination='product', but {repeated} do."
                raise ValueError(msg)
            self.combinations = list(itertools.product(*self.dataset_groups))
        elif combination == "zip":
            if not all(len(group) == len(self.dataset_groups[0]) for group in self.dataset_groups):
                msg = (
                    f"Dataset_groups must have the same length for combination='zip', "
                    f"but got {[len(group) for group in self.dataset_groups]}."
                )
                raise ValueError(msg)
            self.combinations = list(zip(*self.dataset_groups, strict=True))
        else:
            msg = f"Unknown combination type: {combination}"
            raise ValueError(msg)

    def build_dataset(
        self,
        data_readers: dict[str, DataReader],
        relative_date_indices: dict[str, TimeIndices],
        *,
        fake_dataloading: bool = False,
    ) -> MultiDomainDataset:
        if set(data_readers) != set(itertools.chain.from_iterable(self.dataset_groups)):
            msg = (
                f"Dataset_groups {self.dataset_groups} must contain exactly the configured datasets "
                f"{list(data_readers)}."
            )
            raise ValueError(msg)
        return MultiDomainDataset(
            [
                MultiDataset(
                    {name: data_readers[name] for name in combination},
                    {name: relative_date_indices[name] for name in combination},
                    fake_dataloading=fake_dataloading,
                )
                for combination in self.combinations
            ],
        )

    def co_loaded_datasets(self, _: Sequence[str]) -> list[frozenset[str]]:
        return [frozenset(c) for c in self.combinations]

    def check_dataset_compatibility(self, dataset: MultiDomainDataset, **options: object) -> None:
        # Datasets of one group feed the same encoder, so they must share their variable order.
        for group in self.dataset_groups:
            check_datasets_variables_order({name: dataset.name_to_index[name] for name in group})
        check_datasets_variables_compatibility(
            {name: data.typed_variables for name, data in dataset.data.items()},
            **options,
        )
