# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Base class for receiving telemetry events in code.

Subclass `TelemetrySubscriber`, name the telemetry loggers to listen to, and implement
what to do with each event::

    class MySubscriber(TelemetrySubscriber):
        @property
        def logger_names(self) -> list[str]:
            return ["telemetry.tbp.monty.frameworks.models.graph_matching"]

        def _consume(self, schema: TelemetrySchema) -> None:
            print(schema.kind)

    subscriber = MySubscriber()  # starts listening immediately
    ...
    subscriber.unsubscribe()  # stops listening

A telemetry logger is named after the module that emits the events, prefixed with
``telemetry.``. Each one must be listed explicitly: listening to ``telemetry.tbp.monty``
does not include the modules under it.
"""

import abc
import logging

from tbp.monty.telemetry.schemas import TelemetrySchema


class TelemetrySubscriber(logging.Handler, metaclass=abc.ABCMeta):
    """Logging handler that receives telemetry events as soon as they are emitted.

    Subclasses must implement the `logger_names` property and the `_consume()` method.

    Events are processed on the thread that emits them, so a slow `_consume()` slows
    down the experiment.
    """

    loggers: set[logging.Logger]
    """Loggers currently subscribed to."""

    def __init__(self, **kwargs) -> None:
        """Creates the subscriber and starts listening.

        Events can arrive as soon as this returns, so subclasses should set the
        attributes used by `logger_names` and `_consume()` before calling it.

        Args:
            **kwargs: Forwarded to superclass.
        """
        super().__init__(**kwargs)
        self.loggers = set()
        self.subscribe()

    @property
    @abc.abstractmethod
    def logger_names(self) -> list[str]:
        """Names of the telemetry loggers to listen to."""
        ...

    def subscribe(self) -> None:
        """Starts listening. Called automatically on creation."""
        for name in self.logger_names:
            logger = logging.getLogger(name)
            logger.addHandler(self)  # idempotent
            self.loggers.add(logger)

    def unsubscribe(self) -> None:
        """Stops listening. Call `subscribe()` to resume."""
        for logger in self.loggers:
            logger.removeHandler(self)
        self.loggers.clear()

    def emit(self, record: logging.LogRecord) -> None:
        """Passes the event of an incoming log record to `_consume()`.

        Args:
            record: Log record created by a `TelemetryPublisher`.

        Raises:
            TypeError: If the record does not contain a telemetry schema.
        """
        schema = record.msg
        if not isinstance(schema, TelemetrySchema):
            raise TypeError(f"Expecting TelemetrySchema but got {type(schema)}")
        self._consume(schema)

    @abc.abstractmethod
    def _consume(self, schema: TelemetrySchema) -> None:
        """Processes a single event.

        Args:
            schema: The received event.
        """
        ...
