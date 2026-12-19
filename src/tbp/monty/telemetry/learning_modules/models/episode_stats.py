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


class EpisodeStatsPayload(EpisodeTelemetryPayload):
    """Payload of the events produced by `LMTelemetryHandler`.

    Contains aggregated overall episode statistics of the experiment.
    """

    stats: Mapping
    """Stats data dictionary to pass along to subscribers, e.g. Wandb connector."""

    train_episodes_to_total: Mapping[int, int] | None = None
    """Maps local train episode numbers to global ones. Detailed stats only."""

    eval_episodes_to_total: Mapping[int, int] | None = None
    """Maps local eval episode numbers to global ones. Detailed stats only."""
