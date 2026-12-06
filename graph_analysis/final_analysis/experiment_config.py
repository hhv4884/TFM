import os


def make_column(label, root, method_folder=None):
    return {
        "label": label,
        "data_path": root,
        "method_path": (
            os.path.join(root, method_folder) if method_folder is not None else None
        ),
    }


def build_experiment_groups(roots):
    groups = {}
    difficulties = [0.3, 0.6, 1.0]
    groups["backbone_by_difficulty"] = [
        make_column(
            f"Difficulty {difficulty}",
            root,
            "backbone_alpha_0.01",
        )
        for difficulty, root in zip(
            difficulties,
            roots["difficulty"],
        )
    ]
    groups["disparity_by_difficulty"] = [
        make_column(
            f"Difficulty {difficulty}",
            root,
            "disparity_alpha_0.5_both_ends_True",
        )
        for difficulty, root in zip(
            difficulties,
            roots["difficulty"],
        )
    ]
    groups["threshold_by_difficulty"] = [
        make_column(
            f"Difficulty {difficulty}",
            root,
            "threshold_median",
        )
        for difficulty, root in zip(
            difficulties,
            roots["difficulty"],
        )
    ]
    groups["weighted_graph_by_difficulty"] = [
        make_column(
            f"Difficulty {difficulty}",
            root,
        )
        for difficulty, root in zip(
            difficulties,
            roots["difficulty"],
        )
    ]
    backbone_alphas = [0.05, 0.01, 0.1]
    backbone_root = roots["backbone"]
    groups["backbone_by_alpha"] = [
        make_column(
            f"Alpha {alpha}",
            backbone_root,
            f"backbone_alpha_{alpha:g}",
        )
        for alpha in backbone_alphas
    ]
    disparity_alphas = [0.5, 0.1, 0.05]
    disparity_root = roots["disparity"]
    groups["disparity_by_alpha"] = [
        make_column(
            f"Alpha {alpha}",
            disparity_root,
            f"disparity_alpha_{alpha:g}_both_ends_True",
        )
        for alpha in disparity_alphas
    ]
    thresholds = [50, 90, 95]
    threshold_root = roots["threshold"]
    groups["threshold_by_percentile"] = [
        make_column(
            f"Threshold {threshold}",
            threshold_root,
            f"threshold_{threshold}",
        )
        for threshold in thresholds
    ]
    return groups
