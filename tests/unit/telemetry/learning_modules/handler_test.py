# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

import json
import logging
from typing import Any, Self, cast
from unittest import TestCase

from tbp.monty import telemetry
from tbp.monty.frameworks.models import graph_matching
from tbp.monty.frameworks.models.graph_matching import GraphLM
from tbp.monty.telemetry.formatters import JsonFormatter
from tbp.monty.telemetry.learning_modules.handler import LMTelemetryHandler
from tbp.monty.telemetry.learning_modules.models.base import (
    LMStateBundle,
    LMStateUpdate,
    LMTelemetryPayload,
)
from tbp.monty.telemetry.schemas import TelemetryEvent
from tests.unit.frameworks.models.fakes.learning_modules import FakeLearningModule


class FakeState(LMStateUpdate):
    detected_object: str | None

    @classmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:
        return cls(detected_object=lm.detected_object)


class OtherFakeState(LMStateUpdate):
    @classmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:  # noqa: ARG003
        return cls()


def make_lm(detected_object: str | None = None) -> GraphLM:
    lm = cast("Any", FakeLearningModule())  # type: ignore[abstract]
    lm.learning_module_id = "LM_0"
    lm.detected_object = detected_object
    return lm


class LMTelemetryHandlerTest(TestCase):
    def setUp(self) -> None:
        self.telemeter = telemetry.getTelemeter(graph_matching.__name__)
        self.addCleanup(self.telemeter.setLevel, self.telemeter.level)
        self.telemeter.setLevel(logging.INFO)

        self.handler = LMTelemetryHandler()
        self.addCleanup(self.handler.unsubscribe)

    def test_records_emitted_state(self) -> None:
        self.telemeter.info(FakeState.make_event(make_lm("mug")))

        state = self.handler.lm_tracker.get_state("LM_0", FakeState)
        self.assertEqual(state, FakeState(detected_object="mug"))

    def test_records_all_states_of_a_payload(self) -> None:
        lm = make_lm("mug")
        bundle: LMStateBundle = {
            FakeState: FakeState.from_graph_lm(lm),
            OtherFakeState: OtherFakeState.from_graph_lm(lm),
        }
        self.telemeter.info(LMTelemetryPayload.make_event("Both", lm, bundle))

        self.assertEqual(self.handler.lm_tracker.get_bundle("LM_0"), bundle)

    def test_ignores_events_without_lm_payload(self) -> None:
        self.telemeter.info(TelemetryEvent(kind="Other"))
        self.telemeter.info(TelemetryEvent(kind="Other", event_payload="text"))

        self.assertEqual(self.handler.lm_tracker.lm_ids(), [])

    def test_receives_nothing_after_unsubscribe(self) -> None:
        self.handler.unsubscribe()
        self.telemeter.info(FakeState.make_event(make_lm()))

        self.assertEqual(self.handler.lm_tracker.lm_ids(), [])


class LMTelemetryPayloadTest(TestCase):
    def test_event_is_json_serializable(self) -> None:
        event = FakeState.make_event(make_lm("mug"))
        record = logging.LogRecord("name", logging.INFO, "path", 1, event, (), None)

        data = json.loads(JsonFormatter().format(record))

        self.assertEqual(data["kind"], "FakeState")
        self.assertEqual(
            data["event_payload"],
            {
                "lm_id": "LM_0",
                "lm_type": "FakeLearningModule",
                "state_bundle": {"FakeState": {"detected_object": "mug"}},
            },
        )
