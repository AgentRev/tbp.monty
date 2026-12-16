# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Self

from tbp.monty.telemetry.learning_modules.models.base import LMStateUpdate

if TYPE_CHECKING:
    from tbp.monty.frameworks.models.graph_matching import GraphLM


class TerminalState(Enum):
    # TODO: move class outside telemetry module?
    UNDEFINED = "undefined"
    MATCH = "match"
    NO_MATCH = "no_match"
    TIME_OUT = "time_out"

    @classmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:
        """Extracts the LM terminal state and turns it into an enum value.

        Returns:
            The enum value.
        """
        # TODO: maybe unneeded, do directly in set_individual_ts?
        try:
            return cls(lm.terminal_state)
        except ValueError:
            return cls.UNDEFINED


class LMRecognitionState(LMStateUpdate):
    """Learning module state data emitted upon object recognition."""

    terminal_state: TerminalState
    """Terminal state of the learning module."""

    detected_object: str | None
    """ID of the object detected by the learning module."""

    @classmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:
        """Populates a recognition state update from a `GraphLM`.

        Returns:
            The state update.
        """
        return cls(
            terminal_state=TerminalState.from_graph_lm(lm),
            detected_object=lm.detected_object,
        )
