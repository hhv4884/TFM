import os


def make_column(label, root, method_folder=None):
    return {
        "label": label,
        "data_path": root,
        "method_path": (
            os.path.join(root, method_folder) if method_folder is not None else None
        ),
    }


def build_experiment_groups(experiment_roots):
    difficulties = [0.3, 0.6, 1.0]
    groups = []
    groups.extend([
        {
            "name": "backbone_by_difficulty",
            "roots": experiment_roots["difficulty"],
            "labels": [str(d) for d in difficulties]
        },
        {
            "name": "disparity_by_difficulty",
            "roots": experiment_roots["difficulty"],
            "labels": [str(d) for d in difficulties]
        },
        {
            "name": "threshold_by_difficulty",
            "roots": experiment_roots["difficulty"],
            "labels": [str(d) for d in difficulties]
        },
        {
            "name": "weighted_graph_by_difficulty",
            "roots": experiment_roots["difficulty"],
            "labels": [str(d) for d in difficulties]
        }
    ])
    for i, difficulty in enumerate(difficulties):
        groups.extend([
            {
                "name": f"backbone_by_alpha_{difficulty}",
                "roots": [experiment_roots["backbone"][i]],
                "labels": [str(difficulty)]
            },
            {
                "name": f"disparity_by_alpha_{difficulty}",
                "roots": [experiment_roots["disparity"][i]],
                "labels": [str(difficulty)]
            },
            {
                "name": f"threshold_by_percentile_{difficulty}",
                "roots": [experiment_roots["threshold"][i]],
                "labels": [str(difficulty)]
            }
        ])
    return groups
