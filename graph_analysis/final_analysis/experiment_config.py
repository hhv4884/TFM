
import os


def make_column(label, root, method_folder=None):
    return {
        "label": label,
        "data_path": root,
        "method_path": (
            os.path.join(root, method_folder)
            if method_folder is not None
            else None
        ),
    }


def build_experiment_groups(experiment_roots):
    difficulties = [0.3, 0.6, 1.0]
    groups = {
        "backbone_by_difficulty": [],
        "disparity_by_difficulty": [],
        "threshold_by_difficulty": [],
        "weighted_graph_by_difficulty": [],
    }
    for i, difficulty in enumerate(difficulties):
        root = experiment_roots["difficulty"][i]
        groups["backbone_by_difficulty"].append(
            make_column(str(difficulty), root, f"backbone_alpha_{0.01:g}")
        )
        groups["disparity_by_difficulty"].append(
            make_column(
                str(difficulty),
                root,
                f"disparity_alpha_{0.05:g}_both_ends_True",
            )
        )
        groups["threshold_by_difficulty"].append(
            make_column(str(difficulty), root, "threshold_90")
        )
        groups["weighted_graph_by_difficulty"].append(
            make_column(str(difficulty), root, "weighted_graph")
        )
    for i, difficulty in enumerate(difficulties):
        root = experiment_roots["backbone"][i]
        groups[f"backbone_by_alpha_{difficulty}"] = [
            make_column(
                str(alpha),
                root,
                f"backbone_alpha_{alpha:g}",
            )
            for alpha in (0.05, 0.01, 0.1)
        ]
        root = experiment_roots["disparity"][i]
        groups[f"disparity_by_alpha_{difficulty}"] = [
            make_column(
                str(alpha),
                root,
                f"disparity_alpha_{alpha:g}_both_ends_True",
            )
            for alpha in (0.5, 0.1, 0.05)
        ]
        root = experiment_roots["threshold"][i]
        groups[f"threshold_by_percentile_{difficulty}"] = [
            make_column(
                str(threshold),
                root,
                f"threshold_{threshold}",
            )
            for threshold in (50, 90, 95)
        ]
    return groups
