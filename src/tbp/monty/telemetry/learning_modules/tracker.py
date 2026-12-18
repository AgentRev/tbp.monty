# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from typing import cast

from tbp.monty.telemetry.learning_modules.models.base import (
    LMStateBundle,
    LMStateUpdate,
    LMTelemetryPayload,
)


class LMTelemetryTracker:
    """Tracks the most recently received state of each type per LM.

    States are extracted from the ``state_bundle`` of received payloads.
    Covers the current episode. An LM is added when its first payload arrives.
    """

    _states: dict[str, dict[type[LMStateUpdate], LMStateUpdate]]
    """Structure: {lm_id: {state_type: state, ...}, ...}"""

    def __init__(self) -> None:
        self._states = {}

    def record(self, lm_id: str, payload: LMTelemetryPayload) -> None:
        """Stores a payload's states, replacing previous states of the same types.

        Args:
            lm_id: ID of the LM that emitted the payload.
            payload: The received payload.
        """
        self._states.setdefault(lm_id, {}).update(payload.state_bundle)

    def get_state[T: LMStateUpdate](self, lm_id: str, state_type: type[T]) -> T | None:
        """Returns the last state of type `state_type` received for an LM.

        Args:
            lm_id: ID of the LM.
            state_type: The `LMStateUpdate` subtype to look up.

        Returns:
            The state, or ``None`` if none found.
        """
        return cast("T | None", self._states.get(lm_id, {}).get(state_type))

    def get_bundle(self, lm_id: str) -> LMStateBundle:
        """Returns a bundle of the last states of each type received for an LM.

        Args:
            lm_id: ID of the LM.

        Returns:
            A read-only view of the LM's states, empty if the LM was not received.
        """
        return self._states.get(lm_id, {})

    def lm_ids(self) -> list[str]:
        """Returns the IDs of all tracked LMs, in order of first received payload.

        Returns:
            The LM IDs.
        """
        return list(self._states.keys())

    def clear(self) -> None:
        """Removes all tracked LMs and states."""
        self._states.clear()
