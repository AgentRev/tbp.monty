# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from typing import TYPE_CHECKING, Self, cast

import numpy as np

from tbp.monty.telemetry.learning_modules.models.base import (
    LMStateUpdate,
    LMTelemetryPayload,
)
from tbp.monty.telemetry.learning_modules.models.recognition import LMRecognitionState
from tbp.monty.telemetry.schemas import TelemetryEvent

if TYPE_CHECKING:
    from tbp.monty.frameworks.models.evidence_matching.learning_module import (
        EvidenceGraphLM,
    )
    from tbp.monty.frameworks.models.feature_location_matching import FeatureGraphLM
    from tbp.monty.frameworks.models.graph_matching import GraphLM


class LMStepState(LMStateUpdate):
    """Learning module state data emitted at every step."""

    is_on_object: bool
    """Indicates if ``GraphLM.buffer.on_object[0]`` is truthy."""

    processed_steps: int
    """Result of `GraphLM.buffer.get_num_processed_steps()`."""

    location: Sequence[float] | None
    """Result of `GraphLM.buffer.get_current_location()`."""

    buffer_stats: MutableMapping
    """Equivalent of `GraphLM.buffer.stats`."""

    buffer_locations: Sequence[Sequence[float]] | None
    """Equivalent of `GraphLM.buffer.locations`."""

    buffer_features: Mapping | None
    """Equivalent of `GraphLM.buffer.features`."""

    buffer_displacements: Mapping | None
    """Equivalent of `GraphLM.buffer.displacements`."""

    stepwise_target_object: str | None
    """Equivalent of `GraphLM.stepwise_target_object`."""

    stepwise_targets_list: Sequence[str | None] | None
    """Equivalent of `GraphLM.stepwise_targets_list`."""

    graph_id_to_target: Mapping
    """Equivalent of `GraphLM.graph_id_to_target`."""

    target_to_graph_id: Mapping
    """Equivalent of `GraphLM.target_to_graph_id`."""

    detected_pose: Sequence[float | None] | None
    """Equivalent of `GraphLM.detected_pose`."""

    symmetry_evidence: int
    """Equivalent of `GraphLM.symmetry_evidence`."""

    current_mlh: Mapping | None
    """Result of `EvidenceGraphLM.buffer.get_current_mlh()`."""

    possible_matches: Sequence[str]
    """Result of `GraphLM.get_possible_matches()`."""

    possible_paths: Mapping
    """Equivalent of `GraphLM.possible_paths`."""

    possible_poses: Mapping | None
    """Equivalent of `GraphLM.possible_poses`."""

    path_similarity_threshold: float | None
    """Equivalent of `EvidenceGraphLM.path_similarity_threshold`."""

    pose_similarity_threshold: float | None
    """Equivalent of `EvidenceGraphLM.pose_similarity_threshold`."""

    @classmethod
    def from_graph_lm(cls, lm: GraphLM) -> Self:
        """Populates a step state update from a `GraphLM`.

        Returns:
            The state update.
        """
        # First, try to get data that is specific to child classes of GraphLM

        eg_lm = cast("EvidenceGraphLM", lm)

        try:
            current_mlh = eg_lm._get_current_mlh()
        except AttributeError:
            current_mlh = None

        try:
            path_similarity_threshold = eg_lm.path_similarity_threshold
            pose_similarity_threshold = eg_lm.pose_similarity_threshold
        except AttributeError:
            path_similarity_threshold = None
            pose_similarity_threshold = None

        fg_lm = cast("FeatureGraphLM", lm)

        try:
            possible_poses = fg_lm.possible_poses
        except AttributeError:
            possible_poses = None

        if path_similarity_threshold is None and pose_similarity_threshold is None:
            try:
                path_similarity_threshold = fg_lm.path_similarity_threshold
                pose_similarity_threshold = fg_lm.pose_similarity_threshold
            except AttributeError:
                pass

        # Then, construct the state

        # TODO: maybe use numpydantic to keep ndarrays instead of .tolist()?

        location = lm.buffer.current_location()
        if isinstance(location, np.ndarray):
            location = location.tolist()

        detected_pose = lm.detected_pose
        if isinstance(lm.detected_pose, np.ndarray):
            detected_pose = lm.detected_pose.tolist()

        # CAVEAT: Pydantic shallow-copies Dict / Mapping variables. Keys that an LM sets
        # after this call are not reflected here, but nested lists and dicts are still
        # live references owned by the LMs, subject to being altered at every step. This
        # could be problematic for threaded telemetry subscribers. The ".copy()" TODOs
        # indicate those variables. Deep copying would isolate the contents for thread
        # safety, but at the cost of some performance overhead.
        # Perhaps `ThreadedTelemetrySubscriber` could handle copying dict members in a
        # generic manner as needed.
        return cls(
            # TODO: maybe have LearningModule accessors for these instead?
            is_on_object=(len(lm.buffer.on_object) > 0 and lm.buffer.on_object[0] != 0),
            processed_steps=lm.buffer.get_num_processed_steps(),
            location=location,
            buffer_stats=lm.buffer.stats,  # TODO .copy()?
            buffer_locations=lm.buffer.locations.tolist(),
            buffer_features=lm.buffer.features,  # TODO .copy()?
            buffer_displacements=lm.buffer.displacements,  # TODO .copy()?
            stepwise_target_object=lm.stepwise_target_object,
            stepwise_targets_list=lm.stepwise_targets_list,  # TODO .copy()?
            graph_id_to_target=lm.graph_id_to_target,  # TODO .copy()?
            target_to_graph_id=lm.target_to_graph_id,  # TODO .copy()?
            detected_pose=detected_pose,
            symmetry_evidence=lm.symmetry_evidence,
            current_mlh=current_mlh,
            possible_matches=lm.get_possible_matches(),
            possible_paths=lm.possible_paths,  # TODO .copy()?
            possible_poses=possible_poses,  # TODO .copy()?
            path_similarity_threshold=path_similarity_threshold,
            pose_similarity_threshold=pose_similarity_threshold,
        )


class LMStepTelemetry:
    """Learning module state updates emitted at every step."""

    def __new__(cls, *_args, **_kwargs):
        raise TypeError(f"{cls.__name__} is a static class and cannot be instantiated")

    @classmethod
    def make_event(cls, lm: GraphLM) -> TelemetryEvent:
        """Populates an event with a bundle of all step-related LM state updates.

        Returns:
            The event schema.
        """
        return LMTelemetryPayload.make_event(
            kind=cls.__name__,
            lm=lm,
            state_bundle={
                LMRecognitionState: LMRecognitionState.from_graph_lm(lm),
                LMStepState: LMStepState.from_graph_lm(lm),
            },
        )
