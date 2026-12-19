# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Telemetry for learning modules (LMs).

Lets an LM report parts of its state while an experiment runs, and lets other code read
the latest reported state of each LM.

- `LMStateUpdate`: base class for the data you want to report. Define one subclass per
  kind of state.
- `LMTelemetryPayload`: what gets sent. Holds one or more state updates, along with the
  ID and type of the LM they came from.
- `LMTelemetryHandler`: receives the payloads.
- `LMTelemetryTracker`: used by the handler to remember the latest states of each LM.

1. Define the state to report::

    class DetectionState(LMStateUpdate):
        detected_object: str | None

        @classmethod
        def from_graph_lm(cls, lm: GraphLM) -> Self:
            return cls(detected_object=lm.detected_object)

2. Emit it from the LM's module::

    telemeter = telemetry.getTelemeter(__name__)
    telemeter.info(DetectionState.make_event(lm))

3. Create a handler before the events are emitted, then read the latest state::

    handler = LMTelemetryHandler()
    ...
    state = handler.lm_tracker.get_state(lm.learning_module_id, DetectionState)

Events below the telemeter's log level are dropped, so ``info`` events only arrive if
that level is enabled. See `tbp.monty.telemetry` for how to configure it.
"""
