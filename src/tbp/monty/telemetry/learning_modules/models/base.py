# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

import abc
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, Self

from pydantic import BaseModel

from tbp.monty.frameworks.models.abstract_monty_classes import LearningModule
from tbp.monty.telemetry.schemas import TelemetryEvent

if TYPE_CHECKING:
    from tbp.monty.frameworks.models.graph_matching import GraphLM


class LMStateUpdate(BaseModel, metaclass=abc.ABCMeta):
    """Parent model for LM state telemetry."""

    VERSION: Final[int] = 1
    """Model version number, incremented on backwards-incompatible field changes.
    For use by a model validator or discriminated union."""

    @classmethod
    @abc.abstractmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:
        """Populates a state update from a `GraphLM`.

        Returns:
            The state update.
        """
        ...

    @classmethod
    def make_event(cls, lm: GraphLM) -> TelemetryEvent:
        """Populates an event from a `GraphLM` with a payload carrying this lone state.

        Returns:
            The event schema.
        """
        return LMTelemetryPayload.make_event(
            kind=cls.__name__,
            lm=lm,
            state_bundle={cls: cls.from_graph_lm(lm)},
        )


type LMStateBundle = Mapping[type[LMStateUpdate], LMStateUpdate]
"""Type-based mapping of LM-related state updates."""


class LMTelemetryPayload(BaseModel):
    """Parent model for LM-related payloads, providing LM identity and state data."""

    lm_id: str
    """Learning module ID."""

    lm_type: type[LearningModule]
    """Learning module type."""

    state_bundle: LMStateBundle
    """Bundle of state updates."""

    @classmethod
    def make_event(
        cls, kind: str, lm: GraphLM, state_bundle: LMStateBundle
    ) -> TelemetryEvent:
        """Populates a new event with an LM state bundle payload.

        Args:
            kind: Event kind identifier.
            lm: Learning module to extract identity info from.
            state_bundle: Bundle of LM state updates.

        Returns:
            The event schema.
        """
        return TelemetryEvent.from_payload(
            kind=kind,
            payload=cls(
                lm_id=lm.learning_module_id,
                lm_type=type(lm),
                state_bundle=state_bundle,
            ),
        )
