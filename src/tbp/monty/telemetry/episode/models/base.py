# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from pydantic import BaseModel

from tbp.monty.frameworks.experiments.mode import ExperimentMode


class EpisodeTelemetryPayload(BaseModel):
    """Parent model for episode-related payloads, providing episode context."""

    mode: ExperimentMode | None
    """Current experiment mode."""

    episode: int
    """Current episode number."""

    step: int
    """Current episode step number."""
