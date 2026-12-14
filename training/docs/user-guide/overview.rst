.. _usage-getting-started:

###################################
 Building your training experiment
###################################

An experiment is defined by four choices, each in its own part of the
configuration. You can change one without touching the others: the same
graph transformer can be trained as a deterministic forecaster, as an
ensemble or as a diffusion model, on one dataset or on several.

.. graphviz::
   :align: center
   :caption: The four choices of an experiment and the config section of each.

   digraph choices {
     rankdir=LR;
     node [width=2.0];

     data   [label=<<b>Data</b><br/> <br/>which datasets, variables,<br/>normalisation, periods>];
     task   [label=<<b>Task</b><br/> <br/>what is learned: inputs,<br/>targets, rollout>];
     method [label=<<b>Training method</b><br/> <br/>how it is learned: single,<br/>ensemble, transport>];
     model  [label=<<b>Model</b><br/> <br/>the architecture and<br/>the graph it runs on>];
     run    [label="training run", fillcolor="#e8f3e8", color="#4f8a4f"];

     data -> run; task -> run; method -> run; model -> run;
   }

Read the pages in this section in the order that fits your question:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   -  -  Page
      -  Read it to ...
   -  -  :doc:`training`
      -  set up data routing, normalisation, the loss, the learning rate
         and the other settings every run needs.
   -  -  :doc:`tasks`
      -  choose between forecasting, downscaling and autoencoding, and
         set up rollout.
   -  -  :doc:`training-methods`
      -  train deterministically, as an ensemble (CRPS) or with
         diffusion / flow matching.
   -  -  :doc:`models`
      -  pick an architecture and configure its encoders, processor and
         decoders.
   -  -  :doc:`multi-datasets`
      -  train on several datasets at once (for example gridded data
         and observations).
   -  -  :doc:`multi-domain-training`
      -  train one model on several domains, one domain per batch.

Before this section, :doc:`basic-set-up` and :doc:`hydra-intro` explain
how to get a first configuration. After it, :doc:`evaluation`,
:doc:`tracking` and :doc:`distributed` cover running, monitoring and
scaling the experiment.
