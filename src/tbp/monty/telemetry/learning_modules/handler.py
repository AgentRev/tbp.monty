# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from typing import cast

from tbp.monty import telemetry
from tbp.monty.frameworks.experiments.logger_args import LoggerArgs
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.models import graph_matching
from tbp.monty.frameworks.models.monty_base import MontyBase
from tbp.monty.telemetry.learning_modules.models.base import LMTelemetryPayload
from tbp.monty.telemetry.learning_modules.models.episode_stats import (
    EpisodeStatsPayload,
)
from tbp.monty.telemetry.learning_modules.models.recognition import LMRecognitionState
from tbp.monty.telemetry.learning_modules.stats import (
    BasicGraphLMStats,
    compare_with_old_logger_data,
)
from tbp.monty.telemetry.learning_modules.tracker import LMTelemetryTracker
from tbp.monty.telemetry.publishers import TelemetryPublisher
from tbp.monty.telemetry.schemas import TelemetryEvent, TelemetrySchema
from tbp.monty.telemetry.subscribers import TelemetrySubscriber


class LMTelemetryHandler(TelemetrySubscriber):
    """Aggregates LM telemetry and forwards the results to downstream subscribers.

    Replaces the reporting logic of `BasicGraphMatchingLogger`. The forwarded
    `EpisodeStatsPayload` events contain the same `self.data` structure as before.
    """

    lm_tracker: LMTelemetryTracker
    """Tracker of the last received state of each type per LM."""

    graph_lm_stats: BasicGraphLMStats
    """Aggregates and formats stats from the tracker."""

    telemeter: TelemetryPublisher
    """Telemeter used to emit `EpisodeStatsPayload` events."""

    @property
    def logger_names(self) -> list[str]:
        """Names of loggers to subscribe to."""
        # Avoids circular import
        from tbp.monty.frameworks.experiments import monty_experiment  # noqa: PLC0415

        return [
            f"telemetry.{monty_experiment.__name__}",
            f"telemetry.{graph_matching.__name__}",
        ]

    def __init__(
        self, stats_type: type[BasicGraphLMStats] = BasicGraphLMStats, **kwargs
    ) -> None:
        """Initializes the LM telemetry subscriber.

        Args:
            stats_type: Class used to aggregate and format stats from the tracker.
            **kwargs: Forwarded to superclass.
        """
        super().__init__(**kwargs)

        self.lm_tracker = LMTelemetryTracker()
        self.graph_lm_stats = stats_type(self.lm_tracker)
        self._modes_with_time_out: set[str] = set()  # TODO: remove!

        self.telemeter = telemetry.getTelemeter(__name__)

    def _consume(self, schema: TelemetrySchema) -> None:
        """Registers incoming events and updates terminal stats."""
        # TODO: validate isinstance(schema, TelemetryEvent) once snapshots introduced?

        schema_data = (schema.model_extra or {}).get("event_payload")

        # The tracker records the payload for that LM ID
        if isinstance(schema_data, LMTelemetryPayload):
            self.lm_tracker.record(schema_data.lm_id, schema_data)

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
        compare_with_old_logger_data(  # TODO: remove!
            self.graph_lm_stats.data, self._modes_with_time_out
        )

        # TODO telemetry: "critical" because this event is mandatory; re-assess
        self.telemeter.critical(
            TelemetryEvent.from_payload(
                kind=EpisodeStatsPayload.__name__,
                payload=EpisodeStatsPayload(
                    stats=self.graph_lm_stats.data,
                    train_episodes_to_total=self.graph_lm_stats.train_episodes_to_total,
                    eval_episodes_to_total=self.graph_lm_stats.eval_episodes_to_total,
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
