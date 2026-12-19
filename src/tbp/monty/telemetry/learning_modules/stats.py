# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

# TODO: split this file and/or move elsewhere?

from pprint import pprint  # TODO: remove!
from typing import Any

import numpy as np
import wandb
from deepdiff import DeepDiff  # TODO: remove!
from sklearn.preprocessing import LabelEncoder

from tbp.monty.experiment.primary_target import PrimaryTarget
from tbp.monty.frameworks.experiments.logger_args import LoggerArgs
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.models.monty_base import MontyBase
from tbp.monty.frameworks.utils.logging_utils import target_data_to_dict
from tbp.monty.telemetry.learning_modules.models.recognition import TerminalState
from tbp.monty.telemetry.learning_modules.models.step import LMStepState
from tbp.monty.telemetry.learning_modules.stats_utils import GraphLMStats
from tbp.monty.telemetry.learning_modules.tracker import LMTelemetryTracker

old_logger_data: dict = {}  # TODO: remove!


# TODO: remove!
def _paths_affected_by_time_out(data: dict, modes_with_time_out: set[str]) -> list[str]:
    """Finds stats that differ because an undefined terminal state is now a time out.

    The old logger reports the performance of such LMs as ``None``.

    Args:
        data: New stats data.
        modes_with_time_out: Modes in which this has occurred so far. Updated in place,
            since the overall stats are affected for the rest of the experiment.

    Returns:
        DeepDiff paths to exclude.
    """
    time_outs = {"time_out", "pose_time_out", "correct_mlh", "confused_mlh"}
    lm_keys = [
        "primary_performance",
        "stepwise_performance",
        "result",
        "rotation_error",
        "possible_object_poses",
        "possible_object_locations",
    ]
    episode_keys = [
        "correct",
        "no_match",
        "confused",
        "correct_mlh",
        "confused_mlh",
        "pose_time_out",
        "time_out",
        "used_mlh_after_time_out",
        "rotation_error",
        "rotation_error_per_lm",
        "lm_performances",
    ]
    paths = []
    for mode in ("train", "eval"):
        stats_key, overall_key = f"{mode}_stats", f"{mode}_overall_stats"
        for episode, new_stats in data["BASIC"][stats_key].items():
            old_stats = old_logger_data["BASIC"][stats_key].get(episode, {})
            lm_names = [
                name
                for name, old_lm_stats in old_stats.items()
                if name.startswith("LM_")
                and old_lm_stats["primary_performance"] is None
                and new_stats.get(name, {}).get("primary_performance") in time_outs
            ]
            overall_path = f"root['BASIC']['{overall_key}'][{episode}]"
            if lm_names:
                modes_with_time_out.add(mode)
                paths += [f"{overall_path}['episode/{key}']" for key in episode_keys]
            paths += [
                f"root['BASIC']['{stats_key}'][{episode}]['{name}']['{key}']"
                for name in lm_names
                for key in lm_keys
            ]
            if mode in modes_with_time_out:
                paths += [
                    f"{overall_path}['{key}']"
                    for key in data["BASIC"][overall_key][episode]
                    if key.startswith("overall/percent_")
                    or key == "overall/avg_rotation_error"
                ]
    return paths


# TODO: remove!
def compare_with_old_logger_data(data: dict, modes_with_time_out: set[str]) -> None:
    """Breaks into the debugger if `data` differs from the old logger's data."""
    ddiff = DeepDiff(
        old_logger_data,
        data,
        ignore_nan_inequality=True,
        exclude_paths=_paths_affected_by_time_out(data, modes_with_time_out),
    )
    if ddiff:
        pprint(ddiff)
        breakpoint()


def _blank_overall_stats() -> dict[str, Any]:
    """Returns zeroed accumulators for overall train/eval stats."""
    return dict(
        num_episodes=0,
        num_correct=0,
        num_correct_mlh=0,
        num_no_match=0,
        num_confused=0,
        num_confused_mlh=0,
        num_pose_time_out=0,
        num_time_out=0,
        num_patch_off_object=0,
        num_no_label=0,
        num_correct_per_lm=0,
        num_correct_mlh_per_lm=0,
        num_no_match_per_lm=0,
        num_confused_per_lm=0,
        num_confused_mlh_per_lm=0,
        num_pose_time_out_per_lm=0,
        num_time_out_per_lm=0,
        num_patch_off_object_per_lm=0,
        num_no_label_per_lm=0,
        episode_correct=0,
        episode_correct_mlh=0,
        episode_no_match=0,
        episode_confused=0,
        episode_confused_mlh=0,
        episode_pose_time_out=0,
        episode_time_out=0,
        episode_avg_prediction_error=[],
        episode_lm_performances=[],
        # Total number of steps performed during the episode,
        # including steps where no sensory data was passed to the learning-modules:
        monty_steps=[],
        # Number of global monty *matching* steps. Counts steps when at least one LM
        # was updated:
        monty_matching_steps=[],
        # Number of steps associated with an individual LM processing data, i.e.
        # can differ across the LMs of a Monty model:
        episode_lm_steps=[],
        episode_lm_steps_indv_ts=[],
        episode_symmetry_evidence=[],
        rotation_errors=[],
        run_times=[],
        # Policy stats
        goal_states_attempted=0,
        goal_state_success_rate=0,
    )


class BasicGraphLMStats:
    """Accumulates and formats train/eval stats for graph LMs across episodes.

    Replaces the aggregation logic of `BasicGraphMatchingLogger`.
    """

    data: dict
    """Stores stats generated by `update_episode_data`."""

    lm_tracker: LMTelemetryTracker
    """Tracker of the last received state of each type per LM."""

    lm_id_to_name_dict: dict[str, str]
    """LM names used in the stats, e.g. "LM_0", keyed by LM ID. Populated by
    `update_episode_data` in order of each LM's first received payload."""

    train_episodes_to_total: dict[int, int] | None = None
    """Maps local train episode numbers to global ones. Detailed stats only."""

    eval_episodes_to_total: dict[int, int] | None = None
    """Maps local eval episode numbers to global ones. Detailed stats only."""

    overall_train_stats: dict[str, Any]
    """Running train stats, accumulated across episodes."""

    overall_eval_stats: dict[str, Any]
    """Running eval stats, accumulated across episodes."""

    def __init__(self, lm_tracker: LMTelemetryTracker) -> None:
        """Initializes stats-related variables.

        Args:
            lm_tracker: Tracker of the last received state of each type per LM.
        """
        self.lm_tracker = lm_tracker
        self.overall_train_stats = _blank_overall_stats()
        self.overall_eval_stats = _blank_overall_stats()
        self.reset()

        # Order of performance_options matters since we check them in sequence for each
        # lm. The lower in the list, the stronger it is to determine overall
        # performance. Performance lower down in the list will always trump higher-up
        # performance values. For example, if we have N LMs and one of them has
        # performance "correct", the overall episode performance is correct. It doesn't
        # matter if all the other LMs have a time_out performance.
        # The three strong terminal condition cases (no_match, confused, correct) need
        # to be listed last. The weaker time out conditions first so they don't
        # overwrite the performance of an LM that caused the episode to end.
        # TODO: what if 2 LMs reach a strong terminal state at the same step? For
        # example if one LM reaches the correct state and the other confused the
        # performance will be logged as correct. However, in this case we would
        # probably want to keep moving or log a conflicting performance.
        # TODO: If we have a time out and look at the mlh, we should take the majority
        # vote and not let correct_mlh win
        self.performance_options = [
            "patch_off_object",
            "no_label",
            "pose_time_out",
            "time_out",
            "confused_mlh",
            "correct_mlh",
            "no_match",
            "confused",
            "correct",
        ]
        self.performance_encoder = LabelEncoder()
        self.performance_encoder.fit(self.performance_options)

    def reset(self) -> None:
        """Clears the per-episode `data` structure and LM names."""
        self.data = self._blank_data()
        self.lm_id_to_name_dict = {}

    @staticmethod
    def _blank_data() -> dict[str, dict[str, Any]]:
        """Returns an empty `self.data` structure for use with `MontyHandler`.

        Preserves the ``BASIC`` / ``DETAILED`` shape previously maintained by
        `BasicGraphMatchingLogger` for handler compatibility.
        """
        return dict(
            BASIC=dict(
                train_stats={},
                train_overall_stats={},
                train_targets={},
                train_actions={},
                train_timing={},
                eval_stats={},
                eval_overall_stats={},
                eval_actions={},
                eval_targets={},
                eval_timing={},
            ),
            DETAILED={},
        )

    def get_stats_per_lm(
        self,
        episode_steps: int,
        matching_steps: int,
        target: PrimaryTarget,
        episode_seed: int,
    ) -> dict[str, dict[str, Any]]:
        """Outer-half equivalent of `logging_utils.get_stats_per_lm`.

        Returns:
            Performance stats of all learning modules.

        """
        performance_dict = {}

        for lm_id, lm_name in self.lm_id_to_name_dict.items():
            lm_perf_dict = GraphLMStats.get_lm_performance_stats(
                state_bundle=self.lm_tracker.get_bundle(lm_id),
                episode_steps=episode_steps,
                matching_steps=matching_steps,
                target=target,
                episode_seed=episode_seed,
            )
            performance_dict[lm_name] = lm_perf_dict

        return performance_dict

    def update_episode_data(self, logger_args: LoggerArgs, model: MontyBase) -> None:
        """Equivalent of `BasicGraphMatchingLogger.update_episode_data`.

        Raises:
            ValueError: If ``logger_args.target`` is ``None``.
        """
        if logger_args.target is None:
            raise ValueError("logger_args.target cannot be None.")

        self.lm_id_to_name_dict = {
            lm_id: f"LM_{i}" for i, lm_id in enumerate(self.lm_tracker.lm_ids())
        }

        target = logger_args.target
        target_data = target_data_to_dict(target)

        performance_dict = self.get_stats_per_lm(
            episode_steps=logger_args.episode_steps,
            matching_steps=logger_args.matching_steps,
            target=target,
            episode_seed=logger_args.episode_seed,
        )

        mode = model.experiment_mode
        episode = (
            logger_args.train_episodes
            if mode is ExperimentMode.TRAIN
            else logger_args.eval_episodes
        )
        actions = model.motor_system.action_sequence
        logger_time = {k: v for k, v in logger_args.__dict__.items() if k != "target"}
        self.data["BASIC"][f"{mode}_stats"][episode] = performance_dict

        self.update_overall_stats(
            mode=mode,
            episode=episode,
            episode_steps=logger_args.episode_steps,
            monty_matching_steps=logger_args.matching_steps,
        )
        overall_stats = self.get_formatted_overall_stats(mode, episode)

        self.data["BASIC"][f"{mode}_overall_stats"][episode] = overall_stats
        self.data["BASIC"][f"{mode}_actions"][episode] = actions
        self.data["BASIC"][f"{mode}_targets"][episode] = target_data
        self.data["BASIC"][f"{mode}_timing"][episode] = logger_time
        self.data["BASIC"][f"{mode}_stats"][episode]["target"] = target_data

    def update_overall_stats(
        self,
        mode: ExperimentMode | None,
        episode: int,
        episode_steps: int,
        monty_matching_steps: int,
    ):
        """Accumulates per-episode stats into the running overall stats dict.

        Mirrors `BasicGraphMatchingLogger.update_overall_stats`.

        An ``undefined`` primary performance is counted as ``time_out``.
        """
        if mode is ExperimentMode.TRAIN:
            stats = self.overall_train_stats
        else:
            stats = self.overall_eval_stats

        lm_performances = []
        for lm_name in self.lm_id_to_name_dict.values():
            # This accumulates stats from all LM
            episode_stats = self.data["BASIC"][f"{mode}_stats"][episode][lm_name]
            performance = episode_stats["primary_performance"]

            if performance == TerminalState.UNDEFINED.value:
                performance = TerminalState.TIME_OUT.value

            if performance is not None:  # in pre training, performance is None
                stats[f"num_{performance}_per_lm"] += 1
                lm_performances.append(performance)

            stats["rotation_errors"].append(episode_stats["rotation_error"])
            stats["run_times"].append(episode_stats["time"])
            stats["episode_lm_steps"].append(episode_stats["num_steps"])
            stats["episode_lm_steps_indv_ts"].append(
                episode_stats["individual_ts_reached_at_step"]
            )
            stats["episode_symmetry_evidence"].append(
                episode_stats["symmetry_evidence"]
            )
            stats["monty_steps"].append(episode_steps)
            stats["monty_matching_steps"].append(monty_matching_steps)
            # older LMs don't have prediction error stats

            if "episode_avg_prediction_error" in episode_stats:
                stats["episode_avg_prediction_error"].append(
                    episode_stats["episode_avg_prediction_error"]
                )

            stats["goal_states_attempted"] = episode_stats["goal_states_attempted"]

            stats["goal_state_success_rate"] = (
                episode_stats["goal_state_achieved"]
                / episode_stats["goal_states_attempted"]
                if episode_stats["goal_states_attempted"]
                else 0  # Handles division by 0
            )

        episode_performance = None
        stats["episode_lm_performances"].append(lm_performances)
        for p in self.performance_options:
            if p in lm_performances:
                # order of performance_options matters since we overwrite here!
                # episode_performance is only no_match if no lm had another
                # performance. That makes it possible for some lms to have no match
                # but still have an overall performance of correct (or other).
                episode_performance = p

        if episode_performance:
            for p in self.performance_options:
                stats[f"episode_{p}"] = int(p == episode_performance)
                stats[f"num_{p}"] += int(p == episode_performance)

        stats["num_episodes"] += 1

    def get_formatted_overall_stats(
        self, mode: ExperimentMode | None, episode: int
    ) -> dict:
        """Formats the running overall stats into a flat dict for Monty handlers.

        Equivalent of `BasicGraphMatchingLogger.get_formatted_overall_stats`.

        Returns:
            A dict of stats suitable to pass directly to ``MontyHandler``, e.g. Wandb.
        """
        if mode is ExperimentMode.TRAIN:
            stats = self.overall_train_stats
        else:
            stats = self.overall_eval_stats

        lm_count = len(self.lm_id_to_name_dict)

        # Stores rotation errors if the object was recognized ("correct")
        correct_rotation_errors = [
            re for re in stats["rotation_errors"] if re is not None
        ]
        episode_re = [
            re for re in stats["rotation_errors"][-lm_count:] if re is not None
        ]
        episode_individual_ts_steps = [
            steps
            for steps in stats["episode_lm_steps_indv_ts"][-lm_count:]
            if steps is not None
        ]
        episode_lm_performances = self.performance_encoder.transform(
            stats["episode_lm_performances"][-1]
        )

        if len(episode_re) == 0:  # object was not recognized
            episode_re = [-1]

        overall_stats = {
            # % for performance per episode. This is the overall performance
            # of a Monty model, individual LMs may have different performances.
            # _mlh performances are determined using the most likely hypothesis
            # after a time out. For instance correct_mlh means that max steps
            # was reached without being confident enough about one object and pose
            # to classify it but the hypothesis with the highest evidence was
            # correct.
            "overall/percent_correct": (
                (stats["num_correct"] + stats["num_correct_mlh"])
                / (stats["num_episodes"])
            )
            * 100,
            "overall/percent_no_match": (
                stats["num_no_match"] / (stats["num_episodes"])
            )
            * 100,
            "overall/percent_confused": (
                (stats["num_confused"] + stats["num_confused_mlh"])
                / (stats["num_episodes"])
            )
            * 100,
            "overall/percent_correct_mlh": (
                (stats["num_correct_mlh"]) / (stats["num_episodes"])
            )
            * 100,
            "overall/percent_confused_mlh": (
                (stats["num_confused_mlh"]) / (stats["num_episodes"])
            )
            * 100,
            "overall/percent_pose_time_out": (
                stats["num_pose_time_out"] / (stats["num_episodes"])
            )
            * 100,
            "overall/percent_time_out": (
                stats["num_time_out"] / (stats["num_episodes"])
            )
            * 100,
            "overall/percent_used_mlh_after_timeout": (
                (stats["num_correct_mlh"] + stats["num_confused_mlh"])
                / (stats["num_episodes"])
            )
            * 100,
            # Mean rotation error on all LMs that recognized the object
            "overall/avg_rotation_error": (
                np.mean(correct_rotation_errors)
                if len(correct_rotation_errors) > 0
                else np.nan
            ),
            "overall/avg_num_lm_steps": (
                np.mean(stats["episode_lm_steps"])
                if len(stats["episode_lm_steps"]) > 0
                else np.nan
            ),
            "overall/avg_num_monty_steps": (
                np.mean(stats["monty_steps"])
                if len(stats["monty_steps"]) > 0
                else np.nan
            ),
            "overall/avg_num_monty_matching_steps": (
                np.mean(stats["monty_matching_steps"])
                if len(stats["monty_matching_steps"]) > 0
                else np.nan
            ),
            "overall/avg_prediction_error": (
                np.mean(stats["episode_avg_prediction_error"])
                if len(stats["episode_avg_prediction_error"]) > 0
                else np.nan
            ),
            "overall/run_time": np.sum(stats["run_times"]) / lm_count,
            # NOTE: does not take into account different runtimes with multiple LMs
            "overall/avg_episode_run_time": (
                np.mean(stats["run_times"]) if len(stats["run_times"]) > 0 else np.nan
            ),
            "overall/num_episodes": stats["num_episodes"],
            # Stats for most recent episode
            # Performance of the overall Monty model
            "episode/correct": stats["episode_correct"] or stats["episode_correct_mlh"],
            "episode/no_match": stats["episode_no_match"],
            "episode/confused": (
                stats["episode_confused"] or stats["episode_confused_mlh"]
            ),
            "episode/correct_mlh": stats["episode_correct_mlh"],
            "episode/confused_mlh": stats["episode_confused_mlh"],
            "episode/pose_time_out": stats["episode_pose_time_out"],
            "episode/time_out": stats["episode_time_out"],
            "episode/used_mlh_after_time_out": stats["episode_correct_mlh"]
            or stats["episode_confused_mlh"],
            "episode/rotation_error": (
                np.mean(episode_re) if len(episode_re) > 0 else np.nan
            ),
            # steps is the max number of steps of all LMs. Some LMs may have taken
            # less steps because they were not on the object all the time.
            "episode/lm_steps": np.max(stats["episode_lm_steps"][-lm_count:]),
            "episode/monty_steps": stats["monty_steps"][-1],
            "episode/monty_matching_steps": stats["monty_matching_steps"][-1],
            "episode/mean_lm_steps_to_indv_ts": (
                np.mean(episode_individual_ts_steps)
                if len(episode_individual_ts_steps) > 0
                else np.nan
            ),
            "episode/run_time": np.max(stats["run_times"][-lm_count:]),
            # Mean symmetry evidence with multiple LMs may be > required evidence
            # since one LM reaching its terminal condition doesn't mean all others do.
            "episode/symmetry_evidence": (
                np.mean(stats["episode_symmetry_evidence"][-lm_count:])
                if len(stats["episode_symmetry_evidence"][-lm_count:]) > 0
                else np.nan
            ),
            "episode/goal_states_attempted": stats["goal_states_attempted"],
            "episode/goal_state_success_rate": stats["goal_state_success_rate"],
            "episode/avg_prediction_error": stats["episode_avg_prediction_error"],
        }

        for p in self.performance_options:
            # % performance for each LM of the Monty model. For instance, some LMs
            # may have no_match but the overall model still recognized the object.
            if p == "correct":
                overall_stats["overall/percent_correct_per_lm"] = (
                    (stats["num_correct_per_lm"] + stats["num_correct_mlh_per_lm"])
                    / (stats["num_episodes"] * lm_count)
                ) * 100
            elif p == "confused":
                overall_stats["overall/percent_confused_per_lm"] = (
                    (stats["num_confused_per_lm"] + stats["num_confused_mlh_per_lm"])
                    / (stats["num_episodes"] * lm_count)
                ) * 100
            elif p in {"correct_mlh", "confused_mlh"}:
                # skip because they are already included in correct and confused stats
                pass
            else:
                overall_stats[f"overall/percent_{p}_per_lm"] = (
                    stats[f"num_{p}_per_lm"] / (stats["num_episodes"] * lm_count)
                ) * 100

        for lm_name in self.lm_id_to_name_dict.values():
            lm_stats = self.data["BASIC"][f"{mode}_stats"][episode][lm_name]
            overall_stats[f"{lm_name}/episode/steps_to_individual_ts"] = lm_stats[
                "individual_ts_reached_at_step"
            ]
            overall_stats[f"{lm_name}/episode/individual_ts_rotation_error"] = lm_stats[
                "individual_ts_rotation_error"
            ]
            if "episode_avg_prediction_error" in lm_stats:
                overall_stats[f"{lm_name}/episode/avg_prediction_error"] = lm_stats[
                    "episode_avg_prediction_error"
                ]

        if lm_count > 1:  # add histograms when running multiple LMs
            overall_stats["episode/rotation_error_per_lm"] = wandb.Histogram(episode_re)
            overall_stats["episode/steps_per_lm"] = wandb.Histogram(
                stats["episode_lm_steps"][-lm_count:]
            )
            overall_stats["episode/steps_per_lm_indv_ts"] = wandb.Histogram(
                episode_individual_ts_steps
            )
            overall_stats["episode/symmetry_evidence_per_lm"] = wandb.Histogram(
                stats["episode_symmetry_evidence"][-lm_count:]
            )
            overall_stats["episode/lm_performances"] = wandb.Histogram(
                episode_lm_performances
            )
            # filter out prediction errors that are nan
            prediction_errors = stats["episode_avg_prediction_error"][-lm_count:]
            valid_prediction_errors = [e for e in prediction_errors if not np.isnan(e)]
            if valid_prediction_errors:
                overall_stats["episode/avg_prediction_error_dist"] = wandb.Histogram(
                    valid_prediction_errors
                )
                overall_stats["episode/avg_prediction_error"] = np.mean(
                    valid_prediction_errors
                )

        return overall_stats


class DetailedGraphLMStats(BasicGraphLMStats):
    """Extends `BasicGraphLMStats` with detailed per-episode LM, SM and motor data.

    Replaces the aggregation logic of `DetailedGraphMatchingLogger`.
    """

    train_episodes_to_total: dict[int, int]
    """Maps local train episode numbers to global episode numbers."""

    eval_episodes_to_total: dict[int, int]
    """Maps local eval episode numbers to global episode numbers."""

    def __init__(self, lm_tracker: LMTelemetryTracker) -> None:
        """Initializes stats-related variables.

        Args:
            lm_tracker: Tracker of the last received state of each type per LM.
        """
        super().__init__(lm_tracker)

        self.train_episodes_to_total = {}
        self.eval_episodes_to_total = {}

    def update_episode_data(self, logger_args: LoggerArgs, model: MontyBase) -> None:
        """Equivalent of `DetailedGraphMatchingLogger.update_episode_data`."""
        # update train / eval stats
        super().update_episode_data(logger_args, model)

        episodes = logger_args.train_episodes + logger_args.eval_episodes
        self.train_episodes_to_total[logger_args.train_episodes] = episodes
        self.eval_episodes_to_total[logger_args.eval_episodes] = episodes

        self.data["DETAILED"][episodes] = self._get_buffer_data(logger_args, model)

    def _get_buffer_data(self, logger_args: LoggerArgs, model: MontyBase) -> dict:
        """Collects detailed LM, SM and motor system data for the current episode.

        Returns:
            The dict to store under ``self.data["DETAILED"][episodes]``.

        Raises:
            ValueError: If no `LMStepState` was received.
        """
        experiment_mode = (
            model.experiment_mode
            if model.experiment_mode is not None
            else ExperimentMode.EVAL
        )
        buffer_data = {}
        for lm_id, lm_name in self.lm_id_to_name_dict.items():  # TODO: loop on tracker items instead
            step_state = self.lm_tracker.get_state(lm_id, LMStepState)
            if step_state is None:
                raise ValueError(f"No LMStepState received for '{lm_name}'")

            lm_dict = {}
            lm_dict.update(logger_args.__dict__)
            locations = np.array(step_state.buffer_locations or []).reshape(-1, 3)
            lm_dict.update({"locations": locations})
            lm_dict.update(step_state.buffer_features or {})
            lm_dict.update({"displacements": step_state.buffer_displacements})
            lm_dict.update(step_state.buffer_stats)
            lm_dict.update(mode=experiment_mode.value)
            lm_dict.update({"stepwise_targets_list": step_state.stepwise_targets_list})
            buffer_data[lm_name] = lm_dict  # NOTE: probably same for all LMs

        for i, sm in enumerate(model.sensor_modules):
            state_dict = sm.state_dict()
            if (
                "raw_observations" in state_dict
                and len(state_dict["raw_observations"]) > 0
            ):
                buffer_data[f"SM_{i}"] = state_dict

        # TODO ensure will work with multiple, independent sensor agents
        buffer_data["motor_system"] = {}
        buffer_data["motor_system"]["action_sequence"] = (
            model.motor_system.action_sequence
        )

        # Some motor systems store additional data specific to their policy, e.g. when
        # principal curvature has informed movements
        buffer_data["motor_system"]["action_details"] = dict(
            model.motor_system._telemetry_surface_action_details.__dict__
        )
        buffer_data["motor_system"]["policy_selector"] = {
            "selected_goals": model.motor_system._policy_selector._selected_goals,
        }

        return buffer_data


class SelectiveEvidenceLMStats(BasicGraphLMStats):
    """Extends `BasicGraphLMStats` with evidence data for object similarity analysis.

    Replaces the aggregation logic of `SelectiveEvidenceLogger`.
    Data stored under ``DETAILED``:
        - evidences for each object and pose at the end of an episode
        - first frame of the view finder
    """

    train_episodes_to_total: dict[int, int]
    """Maps local train episode numbers to global episode numbers."""

    eval_episodes_to_total: dict[int, int]
    """Maps local eval episode numbers to global episode numbers."""

    def __init__(self, lm_tracker: LMTelemetryTracker) -> None:
        """Initializes stats-related variables.

        Args:
            lm_tracker: Tracker of the last received state of each type per LM.
        """
        super().__init__(lm_tracker)

        self.train_episodes_to_total = {}
        self.eval_episodes_to_total = {}

    def update_episode_data(self, logger_args: LoggerArgs, model: MontyBase) -> None:
        """Equivalent of `SelectiveEvidenceLogger.update_episode_data`."""
        # update train / eval stats
        super().update_episode_data(logger_args, model)

        episodes = logger_args.train_episodes + logger_args.eval_episodes
        self.train_episodes_to_total[logger_args.train_episodes] = episodes
        self.eval_episodes_to_total[logger_args.eval_episodes] = episodes

        self.data["DETAILED"][episodes] = self._get_buffer_data(model)

    def _get_buffer_data(self, model: MontyBase) -> dict:
        """Collects evidence LM data and first SM observations for the episode.

        Equivalent of the ``buffer_data`` built by
        `SelectiveEvidenceLogger.update_episode_data`.

        Returns:
            The dict to store under ``self.data["DETAILED"][episodes]``.

        Raises:
            ValueError: If no `LMStepState` was received.
        """
        buffer_data = {}
        for lm_id, lm_name in self.lm_id_to_name_dict.items():  # TODO: loop on tracker items instead
            step_state = self.lm_tracker.get_state(lm_id, LMStepState)
            if step_state is None:
                raise ValueError(f"No LMStepState received for '{lm_name}'")

            buffer_stats = step_state.buffer_stats
            buffer_data[lm_name] = {
                # Save evidences and hypotheses only for last step to save storage
                "evidences_ls": buffer_stats["evidences"][-1],
                "possible_locations_ls": buffer_stats["possible_locations"][-1],
                # possible rotations don't change over time so no indexing here
                "possible_rotations_ls": buffer_stats["possible_rotations"],
                # Save possible matches, mlh and symmetry evidence for all steps
                "possible_matches": buffer_stats["possible_matches"],
                "current_mlh": buffer_stats["current_mlh"],
                "symmetry_evidence": buffer_stats["symmetry_evidence"],
            }

        for i, sm in enumerate(model.sensor_modules):
            state_dict = sm.state_dict()
            if (
                "raw_observations" in state_dict
                and len(state_dict["raw_observations"]) > 0
            ):
                # Only store first observation
                buffer_data[f"SM_{i}"] = state_dict["raw_observations"][0]

        return buffer_data
