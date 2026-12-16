# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from tbp.monty import telemetry
from tbp.monty.frameworks.experiments.logger_args import LoggerArgs
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.loggers.monty_handlers import MontyHandler
from tbp.monty.frameworks.models import graph_matching
from tbp.monty.frameworks.models.monty_base import MontyBase
from tbp.monty.telemetry.episode.models.stats import EpisodeStatsTelemetry
from tbp.monty.telemetry.learning_modules.models.base import LMTelemetryPayload
from tbp.monty.telemetry.learning_modules.models.recognition import LMRecognitionState
from tbp.monty.telemetry.learning_modules.stats import BasicGraphLMStats
from tbp.monty.telemetry.learning_modules.tracker import LMTelemetryTracker
from tbp.monty.telemetry.publishers import TelemetryPublisher
from tbp.monty.telemetry.schemas import TelemetryEvent, TelemetrySchema
from tbp.monty.telemetry.subscribers2 import TelemetrySubscriber


class EpisodeTelemetryHandler(TelemetrySubscriber):
    """Aggregates episode telemetry and forwards the results to downstream subscribers.

    Replaces the reporting logic of `BasicGraphMatchingLogger`. The forwarded
    `EpisodeStatsTelemetry` events contain the same `self.data` structure as before.
    """

    lm_tracker: LMTelemetryTracker
    """Tracker of the last received event per type for each LM."""

    graph_lm_stats: BasicGraphLMStats
    """Accumulates and formats stats from `lm_tracker`."""

    lm_id_to_name_dict: dict[str, str]
    """Stores the `lm_tracker` LM name associated with an LM ID."""

    telemeter: TelemetryPublisher
    """Telemeter used to emit `EpisodeStatsTelemetry` events."""

    @property
    def logger_names(self) -> list[str]:
        """Names of loggers to subscribe to."""
        # Avoids circular import
        from tbp.monty.frameworks.experiments import monty_experiment  # noqa: PLC0415

        return [
            f"telemetry.{monty_experiment.__name__}",
            f"telemetry.{graph_matching.__name__}",
        ]

    def __init__(self, **kwargs) -> None:
        """Initializes the post-episode subscriber.

        Args:
            **kwargs: Forwarded to superclass.
        """
        super().__init__(**kwargs)

        self.lm_tracker = LMTelemetryTracker()
        self.graph_lm_stats = BasicGraphLMStats(self.lm_tracker)
        self.lm_id_to_name_dict = {}

        self.telemeter = telemetry.getTelemeter(__name__)

        if self.telemeter.getEffectiveLevel() < logging.INFO:
            self.telemeter.setLevel(logging.INFO)  # needed for EpisodeStatsTelemetry

    def _consume(self, schema: TelemetrySchema) -> None:
        """Caches incoming events and updates terminal stats."""
        # TODO: validate isinstance(schema, TelemetryEvent) once snapshots introduced?

        schema_data = (schema.model_extra or {}).get("event_payload")

        # Cache the latest telemetry event of each type under its LM name
        if isinstance(schema_data, LMTelemetryPayload):
            lm_name = self.lm_id_to_name_dict.setdefault(
                schema_data.lm_id, f"LM_{len(self.lm_id_to_name_dict)}"
            )
            self.lm_tracker.record(lm_name, schema_data)

        if (
            isinstance(schema_data, LMTelemetryPayload)
            and schema.kind == LMRecognitionState.__name__
        ):
            state = schema_data.state_bundle[LMRecognitionState]
            self._update_terminal_stats(cast("LMRecognitionState", state))

    def _update_terminal_stats(self, event: LMRecognitionState) -> None:
        """Updates terminal stats associated with object recognition events."""
        # TODO: running tallies or not?
        # if mode is ExperimentMode.TRAIN:  # TODO: track mode somehow
        #     stats = self.overall_train_stats
        # else:
        #     stats = self.overall_eval_stats
        # if event.terminal_state == TerminalState.MATCH:
        #     stats["episode_correct"] += 1
        #     stats["num_correct"] += 1
        # elif event.terminal_state == TerminalState.NO_MATCH:
        #     stats["episode_no_match"] += 1
        #     stats["num_no_match"] += 1
        pass

    def post_episode(self, logger_args: LoggerArgs, model: MontyBase) -> None:
        """Updates episode stats, emits them, then flushes episode data."""
        if logger_args.target is None:  # TODO: remove this once handler configurable
            return

        self.graph_lm_stats.update_episode_data(logger_args=logger_args, model=model)
        self.telemeter.info(
            TelemetryEvent.from_payload(
                kind=EpisodeStatsTelemetry.__name__,
                payload=EpisodeStatsTelemetry(
                    stats=self.graph_lm_stats.data,
                    mode=model.experiment_mode,
                    episode=(
                        logger_args.train_episodes
                        if model.experiment_mode is ExperimentMode.TRAIN
                        else logger_args.eval_episodes
                    ),
                    step=logger_args.episode_steps,
                ),
            )
        )
        self._flush()

    def _flush(self) -> None:
        """Resets accumulated episode data."""
        self.graph_lm_stats.reset()
        self.lm_tracker.clear()
        self.lm_id_to_name_dict = {}


class MontyHandlerTelemetryConnector(TelemetrySubscriber):
    """Receives episode stats and forwards them to Monty handlers."""

    @property
    def logger_names(self) -> list[str]:
        """Names of loggers to subscribe to."""
        return [
            f"telemetry.{EpisodeTelemetryHandler.__module__}",
        ]

    def __init__(
        self, handlers: Sequence[MontyHandler], output_dir: Path, **kwargs
    ) -> None:
        """Initializes the subscriber with handlers and output parameters.

        Args:
            handlers: `MontyHandler` instances that receive episode reports via
                ``handler.report_episode()``. Replaces the handler list previously owned
                by `BasicGraphMatchingLogger`.
            output_dir: Output path forwarded to handlers.
            **kwargs: Forwarded to superclass.
        """
        super().__init__(**kwargs)
        self.handlers = handlers
        self.output_dir = output_dir

    def _consume(self, schema: TelemetrySchema) -> None:
        """Processes a single episode stats event."""
        schema_data = (schema.model_extra or {}).get("event_payload")
        if isinstance(schema_data, EpisodeStatsTelemetry):
            self._log_episode(schema_data)

    def _log_episode(self, data: EpisodeStatsTelemetry) -> None:
        """Forwards the episode stats to all handlers.

        Mirrors `BasicGraphMatchingLogger.log_episode`.
        """
        for handler in self.handlers:
            handler.report_episode(data.stats, self.output_dir, data.episode, data.mode)
