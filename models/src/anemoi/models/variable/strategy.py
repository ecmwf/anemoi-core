from abc import ABC
from abc import abstractmethod
from collections import defaultdict

from torch import nn

from anemoi.models.variable.variable_vocabular import VariableVocabulary


class BaseStrategy(nn.Module, ABC):
    """Base strategy for grouping physical variables."""

    @abstractmethod
    def forward(
        self,
        variables: list[str],
        vocabulary: VariableVocabulary,
    ) -> dict[tuple[str, ...], list[int]]: ...


class GlobalStrategy(BaseStrategy):
    """Group all variables together."""

    def forward(
        self,
        variables: list[str],
        vocabulary: VariableVocabulary,
    ) -> dict[tuple[str, ...], list[int]]:
        return {("global",): list(range(len(variables)))}


class GroupWiseStrategy(BaseStrategy):
    """Group variables according to their physical metadata."""

    def __init__(self, group_pressure_by_parameter: bool = False):
        super().__init__()

        self.group_pressure_by_parameter = group_pressure_by_parameter

    def forward(
        self,
        variables: list[str],
        vocabulary: VariableVocabulary,
    ) -> dict[tuple[str, ...], list[int]]:

        groups = defaultdict(list)

        for index, name in enumerate(variables):
            specification = vocabulary.specification_by_name[name]

            if specification.kind == "forcing":
                group = ("forcing",)

            elif specification.vertical_coordinate.type == "pressure":
                if self.group_pressure_by_parameter:
                    group = ("pressure", specification.param)
                else:
                    group = ("pressure",)

            else:
                group = ("surface",)

            groups[group].append(index)

        return dict(groups)
