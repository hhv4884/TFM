import os
from .final_panel import generate_teacher_panel


def generate_all_teacher_panels(
    grouped_experiments,
    output_dir="graph_analysis/results",
):
    os.makedirs(output_dir, exist_ok=True)
    panels = [
        (
            "clustering",
            "Teacher clustering",
            "teacher_clustering.pdf",
        ),
        (
            "popularity",
            "Teacher popularity",
            "teacher_popularity.pdf",
        ),
        (
            "width",
            "Teacher width",
            "teacher_width.pdf",
        ),
        (
            "depth",
            "Teacher depth",
            "teacher_depth.pdf",
        ),
    ]
    for key, title, filename in panels:
        parameter_groups = grouped_experiments.get(key, {})
        if not parameter_groups:
            print(f"No hay experimentos para {title}.")
            continue
        output_path = os.path.join(output_dir, filename)
        print(f"\nGenerando panel: {title}")
        generate_teacher_panel(
            parameter_groups=parameter_groups,
            panel_title=title,
            output_path=output_path,
        )
    print(f"\nPaneles guardados en: {output_dir}")
