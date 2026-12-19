# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from collections.abc import Sequence
from pathlib import Path

from tbp.monty.frameworks.loggers.monty_handlers import MontyHandler
from tbp.monty.telemetry.learning_modules.handler import LMTelemetryHandler
from tbp.monty.telemetry.learning_modules.models.episode_stats import (
    EpisodeStatsPayload,
)
from tbp.monty.telemetry.schemas import TelemetrySchema
from tbp.monty.telemetry.subscribers import TelemetrySubscriber


class MontyHandlerTelemetryConnector(TelemetrySubscriber):
    """Receives episode stats and forwards them to Monty handlers."""

    @property
    def logger_names(self) -> list[str]:
        """Names of loggers to subscribe to."""
        return [
            f"telemetry.{LMTelemetryHandler.__module__}",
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
        if isinstance(schema_data, EpisodeStatsPayload):
            self._log_episode(schema_data)

    def _log_episode(self, data: EpisodeStatsPayload) -> None:
        """Forwards the episode stats to all handlers.

        Mirrors `BasicGraphMatchingLogger.log_episode`.
        """
        kwargs = {}
        if data.train_episodes_to_total is not None:
            kwargs["train_episodes_to_total"] = data.train_episodes_to_total
        if data.eval_episodes_to_total is not None:
            kwargs["eval_episodes_to_total"] = data.eval_episodes_to_total

        for handler in self.handlers:
            handler.report_episode(
                data.stats, self.output_dir, data.episode, data.mode, **kwargs
            )
