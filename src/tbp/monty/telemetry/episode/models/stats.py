# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from collections.abc import Mapping

from tbp.monty.telemetry.episode.models.base import EpisodeTelemetryPayload


class EpisodeStatsTelemetry(EpisodeTelemetryPayload):
    """Event produced by `EpisodeTelemetryHandler`.

    Contains aggregated overall episode statistics of the experiment.
    """

    stats: Mapping
    """Stats data dictionary to pass along to subscribers, e.g. Wandb connector."""
