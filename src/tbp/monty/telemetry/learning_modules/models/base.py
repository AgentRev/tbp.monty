# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Base classes for the data sent in learning module (LM) telemetry events.

To report something new about an LM, subclass `LMStateUpdate`, then emit the event
returned by its `make_event()` method.

To report several states at once, put them in the same payload::

    telemeter.info(
        LMTelemetryPayload.make_event(
            kind="MyLMTelemetry",
            lm=lm,
            state_bundle={
                MyStateA: MyStateA.from_graph_lm(lm),
                MyStateB: MyStateB.from_graph_lm(lm),
            },
        )
    )
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final, Self

from pydantic import BaseModel, field_serializer

from tbp.monty.frameworks.models.abstract_monty_classes import LearningModule
from tbp.monty.telemetry.schemas import TelemetryEvent

if TYPE_CHECKING:
    from tbp.monty.frameworks.models.graph_matching import GraphLM


class LMStateUpdate(BaseModel, metaclass=abc.ABCMeta):
    """Base class for a piece of LM state to report through telemetry.

    Subclasses declare the reported values as fields, and implement `from_graph_lm()` to
    read them from an LM.

    Pydantic does not deep-copy field values. If the LM later modifies a list or dict in
    place, the change may show up in states that were already emitted. Copy such values
    in `from_graph_lm()` if they must not change.
    """

    VERSION: Final[int] = 1
    """Model version number, incremented on backwards-incompatible field changes.
    For use by a model validator or discriminated union."""

    @classmethod
    @abc.abstractmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:
        """Creates a state update from the current state of an LM.

        Args:
            lm: Learning module to read from.

        Returns:
            The state update.
        """
        ...

    @classmethod
    def make_event(cls, lm: GraphLM) -> TelemetryEvent:
        """Creates an event that reports only this state, ready to be emitted.

        The event kind is the name of the class.

        Args:
            lm: Learning module to read from.

        Returns:
            The event, carrying an `LMTelemetryPayload`.
        """
        return LMTelemetryPayload.make_event(
            kind=cls.__name__,
            lm=lm,
            state_bundle={cls: cls.from_graph_lm(lm)},
        )


type LMStateBundle = Mapping[type[LMStateUpdate], LMStateUpdate]
"""State updates keyed by their own class, e.g. ``{MyState: MyState(...)}``."""


class LMTelemetryPayload(BaseModel):
    """One or more state updates, along with the identity of the LM they came from."""

    lm_id: str
    """Learning module ID."""

    lm_type: type[LearningModule]
    """Learning module class. Serialized as the class name."""

    state_bundle: LMStateBundle
    """State updates keyed by their own class. Keys are serialized as class names."""

    @field_serializer("lm_type")
    def _serialize_lm_type(self, lm_type: type[LearningModule]) -> str:
        return lm_type.__name__

    @field_serializer("state_bundle")
    def _serialize_state_bundle(self, state_bundle: LMStateBundle) -> dict[str, Any]:
        return {cls.__name__: state for cls, state in state_bundle.items()}

    @classmethod
    def make_event(
        cls, kind: str, lm: GraphLM, state_bundle: LMStateBundle
    ) -> TelemetryEvent:
        """Creates an event that reports the given states, ready to be emitted.

        Args:
            kind: Name that identifies this type of event.
            lm: Learning module that the states came from.
            state_bundle: State updates to report.

        Returns:
            The event, carrying an `LMTelemetryPayload`.
        """
        return TelemetryEvent.from_payload(
            kind=kind,
            payload=cls(
                lm_id=lm.learning_module_id,
                lm_type=type(lm),
                state_bundle=state_bundle,
            ),
        )
