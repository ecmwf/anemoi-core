.. _knn:

######################
 K-Nearest Neighbours
######################

The k-nearest neighbours (KNN) method is a method for establishing
connections between two sets of nodes. Given two sets of nodes,
(`source`, `target`), the KNN method connects all target nodes to their
``num_nearest_neighbours`` nearest source nodes.

To use this method to build your connections, you can use the following
YAML configuration:

.. code:: yaml

   edges:
     -  source_name: source
        target_name: target
        edge_builders:
        - _target_: anemoi.graphs.edges.KNNEdges
          num_nearest_neighbours: 3

.. note::

   The ``KNNEdges`` method is recommended for the decoder edges, to
   connect all target nodes with the surrounding source nodes.

###############################
 Reversed K-Nearest Neighbours
###############################

The reversed k-nearest neighbours (``ReversedKNNEdges``) method is
similar to the standard KNN method, but instead establishes connections
based on the nearest neighbours of each source node. Given two sets of
nodes, (`source`, `target`), the ``ReversedKNNEdges`` method connects
all source nodes to their ``num_nearest_neighbours`` nearest target
nodes.

To use this method to build your connections, you can use the following
YAML configuration:

.. code:: yaml

   edges:
     -  source_name: source
        target_name: target
        edge_builders:
        - _target_: anemoi.graphs.edges.ReversedKNNEdges
          num_nearest_neighbours: 3

##############################
 Mutual K-Nearest Neighbours
##############################

The mutual k-nearest neighbours (``MutualKNNEdges``) method keeps an edge
between a source node and a target node only when the target is among the
source node's ``reversed_num_nearest_neighbours`` nearest target nodes **and**
the source is among the target node's ``num_nearest_neighbours`` nearest source
nodes. It is the intersection of the ``KNNEdges`` and ``ReversedKNNEdges`` edge
sets.

This is useful across a resolution transition — such as the global/regional
boundary of a stretched grid — where plain ``KNNEdges`` or ``CutOffEdges``
produce lopsided, one-sided coupling. Mutual edges taper connectivity
symmetrically and bound node degree on both sides. ``num_nearest_neighbours``
and ``reversed_num_nearest_neighbours`` may differ to control fan-in and
fan-out independently; when ``reversed_num_nearest_neighbours`` is omitted it
defaults to ``num_nearest_neighbours``.

To use this method to build your connections, you can use the following
YAML configuration:

.. code:: yaml

   edges:
     -  source_name: source
        target_name: target
        edge_builders:
        - _target_: anemoi.graphs.edges.MutualKNNEdges
          num_nearest_neighbours: 3
          reversed_num_nearest_neighbours: 3

Combined with the ``source_mask_attr_name`` / ``target_mask_attr_name``
arguments, it can be confined to the nodes crossing the global/regional
boundary of a stretched grid. A global data node deep in the global interior
is never a mutual neighbour of a regional node, so a single masked edge
connection builder produces only the genuine boundary edges:

.. code:: yaml

   edges:
     -  source_name: data
        target_name: hidden
        edge_builders:
        - _target_: anemoi.graphs.edges.MutualKNNEdges
          num_nearest_neighbours: 8
          reversed_num_nearest_neighbours: 2
          source_mask_attr_name: global_data_mask
          target_mask_attr_name: regional_hidden_mask

#######################
 Lookup-table search
#######################

By default (``backend: auto``) the nearest neighbours are found with a
brute-force search: pyg-lib if installed, scikit-learn otherwise
(``backend: sklearn`` forces scikit-learn). ``KNNEdges`` and
``ReversedKNNEdges`` accept ``backend: lookup`` to search through a
lookup table instead:

.. code:: yaml

   edges:
     -  source_name: hidden
        target_name: data
        edge_builders:
        - _target_: anemoi.graphs.edges.KNNEdges
          num_nearest_neighbours: 3
          backend: lookup

``MutualKNNEdges`` does not accept it, and mutual edges are not really
meant for dynamic node sets: they search in both directions, and a
cached table only makes the search of a fixed node set cheap, so with a
node set that changes, one of the two searches would still be a
brute-force search of it.

The searched nodes are indexed once on a latitude/longitude grid of
cells. Each cell stores every node within
:math:`d_k + 2r` of its centre, where :math:`d_k` is the distance from
the centre to its k-th nearest node and :math:`r` the largest distance
from the centre to a point of the cell. By the triangle inequality this
contains the k nearest nodes of any point in the cell, so the result is
exact (ties may be broken differently). Each query then reads its
cell's handful of candidates, in a Triton kernel on CUDA.

The cell size is half the mean node spacing :math:`\sqrt{4\pi/N}`, so no
grid-specific formula is needed. It only trades build time against
query time and never changes the result: on a 167k-node mesh with 3
neighbours, cells of a quarter of the spacing answer queries about 18%
faster but take 3.6 times longer to build and three times the memory,
while cells of two thirds of the spacing save little build time and
answer queries 10 to 30% slower. The table is meant for node sets that
cover the globe (O-, N- and icosahedral grids, HEALPix, stretched
grids, ...); for regional node sets it raises an error, and the
``auto`` or ``sklearn`` backend should be used instead.

Tables are cached by the name of the searched node set (and its mask,
if one is applied), ``num_nearest_neighbours`` and the device, so that
builders searching the same node set for the same number of neighbours
share one table. Each number of neighbours gets its own table: a cell
stores the candidates needed for the k it was built for, and every query
scans all of them, so serving a 3-neighbour search from a 24-neighbour
table would make it several times slower.

The backend is for node sets that stay fixed, such as a hidden mesh
searched by a graph that is rebuilt every batch. Every use checks that
the searched nodes are the ones the table was built from:

- a node set of a different size is rebuilt, with a warning;
- on the CPU the coordinates are compared exactly on every use, and a
  change is rebuilt, with a warning;
- on CUDA they are compared exactly on the first reuse of a table (a
  change is rebuilt, with a warning), then through a checksum that is
  read without waiting for the GPU, usually on the next use. A change
  found that way raises ``LookupKNNStaleTable``, since the uses in
  between have already returned edges from the old table; the next use
  rebuilds it.

Queries with non-finite coordinates have no nearest nodes and raise a
``ValueError``: at once on the CPU, and on CUDA, checked the same way
as the checksum, from a later use.

Building the table is itself a brute-force search from every cell
centre, with a few cells per searched node, so its cost grows with the
square of the number of searched nodes. It pays off when there are many
more queries than searched nodes (for example millions of data or
observation points against a hidden mesh) or when the same node set is
searched repeatedly. A build expected to take more than about 30
seconds is announced with a warning.

The speed of the search also depends on the order of the queries. The
kernel handles queries in tiles of 32 or 64 consecutive ones, and each
tile scans as many candidates as its widest cell holds. Queries ordered
by location (consecutive queries in the same or neighbouring cells, as
in a grid stored row by row) share cells: the tile's memory reads
overlap and stay in cache. Queries in random order (observations, for
example) each read a different cell. Searching a 167k-node mesh on an
A100:

+------------------+-------------+-------------------+------------+
| 6.5M queries     | random      | sorted by cell    | sorting    |
|                  | order       |                   | (once)     |
+==================+=============+===================+============+
| k = 3            | 1.66 ms     | 0.76 ms           | 3.5 ms     |
+------------------+-------------+-------------------+------------+
| k = 16           | 10.6 ms     | 8.2 ms            | 3.5 ms     |
+------------------+-------------+-------------------+------------+
| k = 64           | 80.4 ms     | 69.0 ms           | 3.5 ms     |
+------------------+-------------+-------------------+------------+

The search does not reorder the queries itself, because for small k
sorting costs more than it saves. Sorting pays off when the same
queries are searched repeatedly, or for large k.

##########################################
 Segmented search for changing point sets
##########################################

The lookup table pays off for a fixed node set. Observations change
every batch and need not cover the globe. For them,
``anemoi.graphs.edges.builders.euclidean.segment_knn`` finds, for each
point, the k nearest points of the same segment (a time window, a
sample) within a distance range. A point is never its own neighbour.
Without a minimum distance (the default), distinct reports at the same
position, such as a station's repeated reports in one window, are
neighbours at distance 0; a minimum distance is exclusive, so
``min_chord=0`` drops them. Points with fewer neighbours in range get
fewer edges.

.. code:: python

   from anemoi.graphs.edges.builders.euclidean.segment_knn import km_to_chord
   from anemoi.graphs.edges.builders.euclidean.segment_knn import segment_knn_edges

   # xyz: (N, 3) unit vectors of the reports, ordered by time window
   source, destination = segment_knn_edges(
       xyz,
       8,
       offsets=[0, n_window_1, n_window_1 + n_window_2],
       min_chord=km_to_chord(2.0),
       max_chord=km_to_chord(150.0),
   )

Nothing is precomputed. On CUDA one of two Triton kernels runs,
chosen automatically:

- a tiled brute force: each query against every point of its segment,
  a few queries against a block of points at a time;
- a cell list bounded by the maximum distance: a query only scans the
  points of the grid cells around its own, one at a time.

Distances are chord distances between unit vectors. They order points
exactly like great-circle (haversine) distances, and ``km_to_chord``
converts the bounds, so the neighbours are the same, without the
trigonometry per pair.

The cell list pays off for large segments and short distances: one
window of surface reports (27,000) and 150 km, for any number of
neighbours up to 64. It has a fixed cost (a sort, about 0.7 ms) and
its work grows with the number of points within the maximum distance
times the number of neighbours, so the tiled kernel is used for:

- segments under 15,000 points;
- long distances for the segment size and number of neighbours
  (surface reports: beyond about 350 km for 8 neighbours);
- no maximum distance, or one above about 3,200 km;
- a maximum of a few metres, where the grid has too many cells.

On the CPU the search is a float64 brute force. The kernels compute
distances in float32 from coordinate differences, exact to under a
metre, so only pairs within that of a bound or of a tie can come out
differently.

Searching 8 neighbours between 2 and 150 km in one window, on an A100
(``auto`` picks the faster kernel):

+-------------------------------+---------------------+-----------+------------+
| reports                       | float64 brute force | tiled     | cell list  |
+===============================+=====================+===========+============+
| 10,000 station-like           | 16 ms               | 0.54 ms   | 0.74 ms    |
+-------------------------------+---------------------+-----------+------------+
| 27,000 surface (00 UTC)       | --                  | 1.9 ms    | 1.4 ms     |
+-------------------------------+---------------------+-----------+------------+
| 100,000 station-like          | 1.2 s               | 26 ms     | 1.7 ms     |
+-------------------------------+---------------------+-----------+------------+
| 1,000,000 station-like        | --                  | 2.4 s     | 39 ms      |
+-------------------------------+---------------------+-----------+------------+
