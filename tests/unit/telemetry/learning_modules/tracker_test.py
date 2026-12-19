# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

from typing import Self
from unittest import TestCase

from tbp.monty.frameworks.models.abstract_monty_classes import LearningModule
from tbp.monty.frameworks.models.graph_matching import GraphLM
from tbp.monty.telemetry.learning_modules.models.base import (
    LMStateBundle,
    LMStateUpdate,
    LMTelemetryPayload,
)
from tbp.monty.telemetry.learning_modules.tracker import LMTelemetryTracker


class FakeStateA(LMStateUpdate):
    value: int = 0

    @classmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:  # noqa: ARG003
        return cls()


class FakeStateB(LMStateUpdate):
    value: int = 0

    @classmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:  # noqa: ARG003
        return cls()


def make_payload(*states: LMStateUpdate) -> LMTelemetryPayload:
    bundle: LMStateBundle = {type(state): state for state in states}
    return LMTelemetryPayload(lm_id="lm_0", lm_type=LearningModule, state_bundle=bundle)


class LMTelemetryTrackerTest(TestCase):
    def setUp(self) -> None:
        self.tracker = LMTelemetryTracker()

    def test_unknown_lm_returns_none(self) -> None:
        self.assertIsNone(self.tracker.get_state("lm_0", FakeStateA))
        self.assertEqual(self.tracker.lm_ids(), [])

    def test_unknown_state_type_for_known_lm_returns_none(self) -> None:
        self.tracker.record("lm_0", make_payload(FakeStateA()))

        self.assertIsNone(self.tracker.get_state("lm_0", FakeStateB))

    def test_new_state_overwrites_old_state_of_same_type(self) -> None:
        old_state = FakeStateA(value=1)
        new_state = FakeStateA(value=2)

        self.tracker.record("lm_0", make_payload(old_state))
        self.tracker.record("lm_0", make_payload(new_state))

        self.assertIs(self.tracker.get_state("lm_0", FakeStateA), new_state)
        self.assertEqual(self.tracker.lm_ids(), ["lm_0"])

    def test_states_from_different_payloads_are_kept_separately(self) -> None:
        state_a = FakeStateA()
        state_b = FakeStateB()

        self.tracker.record("lm_0", make_payload(state_a))
        self.tracker.record("lm_0", make_payload(state_b))

        self.assertIs(self.tracker.get_state("lm_0", FakeStateA), state_a)
        self.assertIs(self.tracker.get_state("lm_0", FakeStateB), state_b)

    def test_all_states_of_a_bundle_are_recorded(self) -> None:
        state_a = FakeStateA()
        state_b = FakeStateB()

        self.tracker.record("lm_0", make_payload(state_a, state_b))

        self.assertIs(self.tracker.get_state("lm_0", FakeStateA), state_a)
        self.assertIs(self.tracker.get_state("lm_0", FakeStateB), state_b)

    def test_partial_bundle_keeps_other_states(self) -> None:
        old_a = FakeStateA(value=1)
        state_b = FakeStateB()
        new_a = FakeStateA(value=2)

        self.tracker.record("lm_0", make_payload(old_a, state_b))
        self.tracker.record("lm_0", make_payload(new_a))

        self.assertIs(self.tracker.get_state("lm_0", FakeStateA), new_a)
        self.assertIs(self.tracker.get_state("lm_0", FakeStateB), state_b)

    def test_lookup_matches_exact_class_only(self) -> None:
        self.tracker.record("lm_0", make_payload(FakeStateA()))

        self.assertIsNone(
            self.tracker.get_state("lm_0", LMStateUpdate)  # type: ignore[type-abstract]
        )

    def test_lm_ids_in_order_of_first_payload(self) -> None:
        self.tracker.record("lm_1", make_payload(FakeStateA()))
        self.tracker.record("lm_0", make_payload(FakeStateA()))
        self.tracker.record("lm_1", make_payload(FakeStateB()))

        self.assertEqual(self.tracker.lm_ids(), ["lm_1", "lm_0"])

    def test_clear_empties_tracker(self) -> None:
        self.tracker.record("lm_0", make_payload(FakeStateA()))
        self.tracker.record("lm_1", make_payload(FakeStateB()))

        self.tracker.clear()

        self.assertEqual(self.tracker.lm_ids(), [])
        self.assertIsNone(self.tracker.get_state("lm_0", FakeStateA))
        self.assertIsNone(self.tracker.get_state("lm_1", FakeStateB))
