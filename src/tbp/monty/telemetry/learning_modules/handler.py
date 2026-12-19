# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Receives learning module (LM) telemetry and keeps the latest state of each LM.

Example::

    handler = LMTelemetryHandler()  # starts listening immediately

    # ... run an episode during which LMs emit telemetry ...

    for lm_id in handler.lm_tracker.lm_ids():
        state = handler.lm_tracker.get_state(lm_id, MyState)

    handler.lm_tracker.clear()  # forget this episode's states
    handler.unsubscribe()  # stop listening
"""

from tbp.monty.frameworks.models import graph_matching
from tbp.monty.telemetry.learning_modules.models.base import LMTelemetryPayload
from tbp.monty.telemetry.learning_modules.tracker import LMTelemetryTracker
from tbp.monty.telemetry.schemas import TelemetrySchema
from tbp.monty.telemetry.subscribers import TelemetrySubscriber


class LMTelemetryHandler(TelemetrySubscriber):
    """Listens for LM telemetry events and records their states in `lm_tracker`.

    Only listens to events emitted from the `graph_matching` module. To receive events
    from other modules, override `logger_names` in a subclass.

    Events that do not carry an `LMTelemetryPayload` are ignored.
    """

    lm_tracker: LMTelemetryTracker
    """Holds the latest states received from each LM."""

    def __init__(self, **kwargs) -> None:
        """Creates the handler and starts listening.

        Args:
            **kwargs: Forwarded to superclass.
        """
        self.lm_tracker = LMTelemetryTracker()
        super().__init__(**kwargs)

    @property
    def logger_names(self) -> list[str]:
        """Names of the telemetry loggers to listen to."""
        return [f"telemetry.{graph_matching.__name__}"]

    def _consume(self, schema: TelemetrySchema) -> None:
        """Records the states carried by an incoming event."""
        payload = (schema.model_extra or {}).get("event_payload")
        if isinstance(payload, LMTelemetryPayload):
            self.lm_tracker.record(payload.lm_id, payload)
