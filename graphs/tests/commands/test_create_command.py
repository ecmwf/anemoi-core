# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import argparse
from pathlib import Path

from torch_geometric.data import HeteroData

from anemoi.graphs.commands.create import Create
from anemoi.graphs.utils import load_graph_from_file


def _run_create(config_path: Path, save_path: Path, *extra: str) -> None:
    command = Create()
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    command.run(parser.parse_args([*extra, str(config_path), str(save_path)]))


def test_create_command_builds_graph(config_file: tuple[Path, str], mock_grids_path: tuple[str, int]):
    """``anemoi-graphs create recipe.yaml graph.pt`` writes the graph of the recipe."""
    tmp_path, config_name = config_file
    save_path = tmp_path / "graph.pt"

    _run_create(tmp_path / config_name, save_path, "--no-description")

    graph = load_graph_from_file(save_path, map_location="cpu")
    assert isinstance(graph, HeteroData)
    assert ("test_nodes", "to", "test_nodes") in graph.edge_types


def test_create_command_overwrite(config_file: tuple[Path, str], mock_grids_path: tuple[str, int]):
    """An existing graph is kept without ``--overwrite`` and rebuilt with it."""
    tmp_path, config_name = config_file
    save_path = tmp_path / "graph.pt"
    save_path.write_bytes(b"not a graph")

    _run_create(tmp_path / config_name, save_path, "--no-description")
    assert save_path.read_bytes() == b"not a graph"

    _run_create(tmp_path / config_name, save_path, "--no-description", "--overwrite")
    assert isinstance(load_graph_from_file(save_path, map_location="cpu"), HeteroData)
