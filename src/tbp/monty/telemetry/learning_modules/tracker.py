# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

from typing import cast

from tbp.monty.telemetry.learning_modules.models.base import (
    LMStateBundle,
    LMStateUpdate,
    LMTelemetryPayload,
)


class LMTelemetryTracker:
    """Tracks the most recently received state of each type, per LM.

    States are extracted from the ``state_bundle`` of received payloads.
    Covers the current episode. An LM is added when its first payload arrives.
    LM names typically start with "LM_".
    """

    _states: dict[str, dict[type[LMStateUpdate], LMStateUpdate]]
    """Structure: {lm_name: {state_type: state, ...}, ...}"""

    def __init__(self) -> None:
        self._states = {}

    def record(self, lm_name: str, payload: LMTelemetryPayload) -> None:
        """Stores a payload's states, replacing previous states of the same types.

        Args:
            lm_name: Name of the LM that emitted the payload.
            payload: The received payload.
        """
        self._states.setdefault(lm_name, {}).update(payload.state_bundle)

    def get[T: LMStateUpdate](self, lm_name: str, state_type: type[T]) -> T | None:
        """Returns the last state of exactly `state_type` received for the LM.

        Args:
            lm_name: Name of the LM.
            state_type: Exact class of the state to look up.

        Returns:
            The state, or ``None`` if the LM or state type was not received.
        """
        return cast("T | None", self._states.get(lm_name, {}).get(state_type))

    def get_state_bundle(self, lm_name: str) -> LMStateBundle:
        """Returns the last state of each type received for the LM, as a bundle.

        Args:
            lm_name: Name of the LM.

        Returns:
            A read-only view of the LM's states, empty if the LM was not received.
        """
        return self._states.get(lm_name, {})

    def lm_names(self) -> list[str]:
        """Returns the names of all tracked LMs, in order of first received payload.

        Returns:
            The LM names.
        """
        return list(self._states)

    def clear(self) -> None:
        """Removes all tracked LMs and states."""
        self._states.clear()
