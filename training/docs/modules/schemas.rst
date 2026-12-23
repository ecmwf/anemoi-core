#########
 Schemas
#########

This module defines pydantic schemas, which are used to validate the
configuration before a training run is started. The top-level config
yaml matches the BaseSchema.

.. autoclass:: anemoi.training.schemas.base_schema.BaseSchema()
   :members:
   :exclude-members: task
   :no-undoc-members:
   :show-inheritance:

.. py:attribute:: anemoi.training.schemas.base_schema.BaseSchema.task

   Task configuration, one of the schemas in
   :mod:`anemoi.training.schemas.tasks` (see :ref:`modules/schemas:Task`).

The schemas below are organised like the config groups of a training
configuration.

******
 Data
******

.. automodule:: anemoi.training.schemas.data
   :members:
   :no-undoc-members:
   :show-inheritance:

************
 Dataloader
************

.. automodule:: anemoi.training.schemas.dataloader
   :members:
   :no-undoc-members:
   :show-inheritance:

*************
 Diagnostics
*************

.. automodule:: anemoi.training.schemas.diagnostics
   :members:
   :no-undoc-members:
   :show-inheritance:

********
 System
********

.. automodule:: anemoi.training.schemas.system
   :members:
   :no-undoc-members:
   :show-inheritance:

*******
 Graph
*******

.. automodule:: anemoi.graphs.schemas.base_graph
   :members:
   :no-undoc-members:
   :show-inheritance:

*******
 Model
*******

.. automodule:: anemoi.models.schemas.models
   :members:
   :no-undoc-members:
   :show-inheritance:

******
 Task
******

The ``task`` entry is validated against ``TaskSchema``, a union of one
schema per task (forecaster, offset forecaster, temporal downscaler,
spatial downscaler, autoencoder) discriminated by ``_target_``.

.. automodule:: anemoi.training.schemas.tasks
   :members:
   :no-undoc-members:
   :show-inheritance:

**********
 Training
**********

.. automodule:: anemoi.training.schemas.training
   :members:
   :no-undoc-members:
   :show-inheritance:
