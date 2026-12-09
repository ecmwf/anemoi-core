# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import argparse
import getpass
import json
import logging
from datetime import UTC
from pathlib import Path

from anemoi.training.commands import Command

LOGGER = logging.getLogger(__name__)


def prepare_mlflow_run_id(
    config: dict,
    owner: str = getpass.getuser(),
    run_name: str | None = None,
) -> tuple[str, str]:
    """Prepare MLflow run metadata.

    Parameters
    ----------
    config : dict
        Training configuration.
    owner : str
        Owner of the training run.
    run_name : str or None
        MLflow run name.

    Returns
    -------
    run_id : str
        The MLflow run ID.
    experiment_id : str
        The MLflow experiment ID.
    """
    import mlflow

    from anemoi.training.checkpoint.sources.run import run_identity_from_config
    from anemoi.training.diagnostics.mlflow.logger import AnemoiMLflowLogger
    from anemoi.utils.mlflow.client import AnemoiMlflowClient

    # Create MLflow client and get experiment
    client = AnemoiMlflowClient(
        config.diagnostics.log.mlflow.tracking_uri,
        authentication=config.diagnostics.log.mlflow.authentication,
    )
    experiment = client.get_experiment_by_name(config.diagnostics.log.mlflow.experiment_name)
    experiment_id = (
        experiment.experiment_id
        if experiment is not None
        else client.create_experiment(config.diagnostics.log.mlflow.experiment_name)
    )

    # An existing run to attach to is expressed as a resume RunIdSource under
    # training.checkpoint.source (a fork mints a fresh run, so it falls through to
    # creating one below). The source class decides what the block means
    # (``run_identity_from_config`` resolves it through ``source_class_from_config``),
    # so a subclass of RunIdSource attaches like its parent; matching the end of the
    # ``_target_`` string here is how this command and the trainer drifted apart.
    existing_run_id = run_identity_from_config(config)[0]

    if existing_run_id is not None:  # Existing run_id
        LOGGER.info("Existing run_id: %s", existing_run_id)
        try:
            client.get_run(existing_run_id)
        except ValueError as e:
            msg = "Invalid run_id provided."
            raise ValueError(msg) from e
        # Return the run being attached to, not None: the caller unpacks two values
        # and writes them to the metadata file the launch script reads. Returning
        # None raised ``TypeError: cannot unpack non-sequence NoneType object`` and
        # left that file unwritten.
        return existing_run_id, experiment_id

    # Create a new run attached to the experiment
    run_name = run_name if run_name is not None else config.diagnostics.log.mlflow.run_name
    run = client.create_run(experiment_id, run_name=run_name)
    run_id = run.info.run_id
    LOGGER.info("Creating new run_id: %s", run_id)

    # Log metadata to MLflow server
    mlflow.set_tracking_uri(config.diagnostics.log.mlflow.tracking_uri)
    client.set_tag(run_id, "mlflow.user", owner)
    client.set_tag(run_id, "dry_run", True)
    client.set_tag(run_id, "mlflow.source.name", "anemoi-training mlflow prepare")

    info = client.anemoi_auth.user_info()
    client.set_tag(run_id, "prepare.user", info.name)
    client.set_tag(run_id, "prepare.username", info.username)
    AnemoiMLflowLogger.log_hyperparams_in_mlflow(
        client,
        run_id,
        config,
        expand_keys=config.diagnostics.log.mlflow.expand_hyperparams,
        clean_params=False,
    )

    return run_id, experiment_id


class MlFlow(Command):
    """Commands to interact with MLflow."""

    @staticmethod
    def add_arguments(command_parser: argparse.ArgumentParser) -> None:
        subparsers = command_parser.add_subparsers(dest="subcommand", required=True)

        help_msg = "Log in and acquire a token from keycloak."
        login = subparsers.add_parser(
            "login",
            help=help_msg,
            description=help_msg,
        )
        login_group = login.add_mutually_exclusive_group()
        login_group.add_argument(
            "--url",
            "-u",
            help="The URL of the authentication server. If not provided, the last used URL will be tried.",
        )
        login_group.add_argument(
            "--all",
            "-a",
            action="store_true",
            help="Log in to all known servers.",
        )
        login_group.add_argument(
            "--list",
            "-l",
            action="store_true",
            help="List all known servers.",
        )
        login.add_argument(
            "--force-credentials",
            "-f",
            action="store_true",
            help="Force a credential login even if a token is available.",
        )

        help_msg = "Synchronise an offline run with an MLflow server."
        sync = subparsers.add_parser(
            "sync",
            help=help_msg,
            description=help_msg,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        sync.add_argument(
            "--source",
            "-s",
            help="The MLflow logs source directory.",
            metavar="DIR",
            required=True,
            default=argparse.SUPPRESS,
        )
        sync.add_argument(
            "--destination",
            "-d",
            help="The destination MLflow tracking URI.",
            metavar="URI",
            required=True,
            default=argparse.SUPPRESS,
        )
        sync.add_argument(
            "--run-id",
            "-r",
            help="The run ID to sync.",
            metavar="ID",
            required=True,
            default=argparse.SUPPRESS,
        )
        sync.add_argument(
            "--experiment-name",
            "-e",
            help="The experiment name to sync to.",
            metavar="NAME",
            default="anemoi-debug",
        )
        sync.add_argument(
            "--authentication",
            "-a",
            action="store_true",
            help="The destination server requires authentication.",
        )
        sync.add_argument(
            "--export-deleted-runs",
            "-x",
            action="store_true",
        )
        sync.add_argument(
            "--verbose",
            "-v",
            action="store_true",
        )
        sync.add_argument(
            "--incremental",
            action="store_true",
            help=(
                "Update the same server run on every call, sending only what is new. Safe to run while the "
                "training is still running. The source must be an offline store. A run must be synced either "
                "with or without --incremental, not both."
            ),
        )
        sync.add_argument(
            "--status",
            choices=["FINISHED", "FAILED", "KILLED"],
            default=None,
            help=(
                "With --incremental: the final status of the server run. By default the server run takes the "
                "offline status once the offline run has ended, and stays RUNNING until then."
            ),
        )

        help_msg = "Create an MLflow run_id given a training configuration."
        prepare = subparsers.add_parser(
            "prepare",
            help=help_msg,
            description=help_msg,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        prepare.add_argument(
            "--config-name",
            default="dev",
            help="Name of the training configuration.",
        )
        prepare.add_argument(
            "--owner",
            default=getpass.getuser(),
            help="Name of the training configuration.",
        )
        prepare.add_argument(
            "--run-name",
            default=None,
            help="MLflow run name.",
        )
        prepare.add_argument(
            "--output",
            default="./mlflow_metadata.json",
            type=Path,
            help="Output file path.",
        )

    @staticmethod
    def run(args: argparse.Namespace) -> None:  # noqa: C901
        if args.subcommand == "login":
            from datetime import datetime

            from anemoi.utils.mlflow.auth import TokenAuth

            if args.list:
                servers = TokenAuth.get_servers()
                if not servers:
                    LOGGER.error("No known servers. Rerun the login command with --url")
                    return
                LOGGER.info("Known servers:")
                for url, refresh_expires in servers:
                    expires = datetime.fromtimestamp(refresh_expires, tz=UTC)
                    if expires < datetime.now(tz=UTC):
                        LOGGER.info(" - %s (expired, login required)", url)
                        continue
                    LOGGER.info(" - %s (expires: %s UTC)", url, expires.strftime("%Y-%m-%d %H:%M:%S"))
                return

            if args.url:
                urls = [args.url]  # specific url
            else:
                urls = [url for url, _ in TokenAuth.get_servers()]  # all urls
                if not args.all and len(urls) > 0:
                    urls = [urls[0]]  # last used url

            if not urls:
                msg = "No URL provided and no past URL found. Rerun the command with --url"
                raise ValueError(msg)

            for url in urls:
                TokenAuth(url=url).login(force_credentials=args.force_credentials)
            return

        if args.subcommand == "sync":
            from urllib.parse import urlparse

            from anemoi.utils.mlflow.utils import health_check

            if args.incremental:
                source = urlparse(args.source)
                if source.scheme and source.netloc:
                    msg = "--incremental needs an offline store as source, not a tracking server"
                    raise ValueError(msg)
                if args.export_deleted_runs:
                    msg = "--export-deleted-runs cannot be used with --incremental"
                    raise ValueError(msg)
            elif args.status:
                msg = "--status can only be used with --incremental"
                raise ValueError(msg)

            extra_tags = {}

            if args.authentication:
                from anemoi.utils.mlflow.auth import TokenAuth

                auth = TokenAuth(url=args.destination)
                auth.login()
                auth.authenticate()

                info = auth.user_info()
                extra_tags["sync.user"] = info.name
                extra_tags["sync.username"] = info.username

            health_check(args.destination)

            log_level = "DEBUG" if args.verbose else "INFO"

            if args.incremental:
                from anemoi.training.utils.mlflow_incremental_sync import LOGGER as SYNC_LOGGER
                from anemoi.training.utils.mlflow_incremental_sync import MlFlowIncrementalSync

                SYNC_LOGGER.setLevel(log_level)
                MlFlowIncrementalSync(
                    args.source,
                    args.destination,
                    args.experiment_name,
                    authentication=args.authentication,
                    extra_tags=extra_tags,
                ).sync(args.run_id, status=args.status)
                return

            from anemoi.training.utils.mlflow_sync import MlFlowSync

            MlFlowSync(
                args.source,
                args.destination,
                args.run_id,
                args.experiment_name,
                args.export_deleted_runs,
                log_level,
                extra_tags=extra_tags,
            ).sync()
            return

        if args.subcommand == "prepare":
            from hydra import compose
            from hydra import initialize

            # Load configuration and resolve schema
            with initialize(version_base=None, config_path="./"):
                config = compose(config_name=args.config_name)

            run_id, experiment_id = prepare_mlflow_run_id(
                config=config,
                owner=args.owner,
                run_name=args.run_name,
            )

            # Dump run ID in output file
            LOGGER.info("Saving run id in file in %s.", args.output)
            mlflow_metadata = {
                "run_id": run_id,
                "experiment_id": experiment_id,
                "experiment_name": config.diagnostics.log.mlflow.experiment_name,
                "tracking_uri": config.diagnostics.log.mlflow.tracking_uri,
            }

            with Path.open(args.output, "w") as fp:
                json.dump(mlflow_metadata, fp)
            return
        return


command = MlFlow
