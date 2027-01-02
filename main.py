import os
import torch
import gc
from core.teacher import (
    create_teacher,
    get_teacher_configurations,
)
from core.datasets import load_dataset
from core.experiment import run_experiment


def get_teacher_group_and_parameter(configuration):
    teacher_type = configuration["teacher_type"]
    parameter = configuration["parameter"]
    if teacher_type == "clustering":
        return "clustering", f"λ = {parameter:g}"
    if teacher_type == "popularity":
        return "popularity", f"κ = {parameter:g}"
    if teacher_type == "width":
        return "width", f"{parameter} neurons"
    if teacher_type == "depth":
        return "depth", f"{parameter} hidden layers"
    raise ValueError(f"Teacher desconocido: {teacher_type}")


def experiment():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grouped_experiments = {
        "clustering": {},
        "popularity": {},
        "width": {},
        "depth": {},
    }
    input_neurons = 100
    output_neurons = 10
    batch_size = 128
    epochs = 200
    noise_std = 0.0
    teachers_number = 1
    datasets_number = 1
    students_number = 1
    student_hidden_neurons = [100]
    student_hidden_layers = len(student_hidden_neurons)
    student_name = "student_100_100_10"
    thresholds = [90]
    backbone_alphas = None
    calculate_disparity = True
    disparity_alphas = [0.05]
    disparity_both_ends = True
    configurations = get_teacher_configurations()
    total_configurations = len(configurations)
    print("\n" + "=" * 70)
    print("INICIO DE LOS EXPERIMENTOS")
    print(f"Configuraciones de teacher: {total_configurations}")
    print(f"Teachers por configuración: {teachers_number}")
    print(f"Datasets por teacher: {datasets_number}")
    print(f"Students por dataset: {students_number}")
    print(
        "Total de entrenamientos:",
        total_configurations * teachers_number * datasets_number * students_number,
    )
    print("=" * 70)
    for configuration_id, configuration in enumerate(configurations):
        configuration_name = configuration["name"]
        teacher_group, parameter_label = get_teacher_group_and_parameter(configuration)
        grouped_experiments[teacher_group].setdefault(
            parameter_label,
            [],
        )
        teacher_type = configuration["teacher_type"]
        parameter = configuration["parameter"]
        teacher_hidden_neurons = configuration["hidden_neurons"]
        print("\n" + "#" * 70)
        print(
            f"CONFIGURACIÓN {configuration_id + 1}/"
            f"{total_configurations}: {configuration_name}"
        )
        print("#" * 70)
        for teacher_id in range(teachers_number):
            print(f"\nGenerando teacher " f"{teacher_id + 1}/{teachers_number}")
            teacher = create_teacher(
                teacher_type=teacher_type,
                input_neurons=input_neurons,
                hidden_neurons=teacher_hidden_neurons,
                output_neurons=output_neurons,
                lam=parameter if teacher_type == "clustering" else None,
                kappa=parameter if teacher_type == "popularity" else None,
                device=device,
            )
            n_samples = 300 * (teacher.hidden_neurons[0])
            print(f"Arquitectura teacher: {teacher_hidden_neurons}")
            print(f"Número de muestras: {n_samples}")
            for dataset_id in range(datasets_number):
                print(f"\n  Generando dataset " f"{dataset_id + 1}/{datasets_number}")
                train_loader, val_loader, scaler = load_dataset(
                    task="regression",
                    batch_size=batch_size,
                    n_samples=n_samples,
                    n_features=input_neurons,
                    n_classes=output_neurons,
                    cluster_std=None,
                    class_sep=None,
                    n_informative=None,
                    n_redundant=None,
                    task_type="regression",
                    teacher_model=teacher,
                    device=device,
                    noise_std=noise_std,
                )
                for student_id in range(students_number):
                    print(
                        f"    Entrenando student " f"{student_id + 1}/{students_number}"
                    )
                    model_id = (
                        f"{student_name}_"
                        f"{configuration_name}_"
                        f"teacher_{teacher_id}_"
                        f"dataset_{dataset_id}_"
                        f"student_{student_id}"
                    )
                    model_output_path = run_experiment(
                        train_loader=train_loader,
                        val_loader=val_loader,
                        input_neurons=input_neurons,
                        hidden_layers=student_hidden_layers,
                        hidden_neurons=student_hidden_neurons,
                        output_neurons=output_neurons,
                        device=device,
                        thresholds=thresholds,
                        epochs=epochs,
                        experiment_name=student_name,
                        model_id=model_id,
                        backbone_alphas=backbone_alphas,
                        calculate_disparity=calculate_disparity,
                        disparity_alphas=disparity_alphas,
                        disparity_both_ends=disparity_both_ends,
                        n_samples=n_samples,
                    )
                    metrics_path = os.path.join(model_output_path, "csv")
                    grouped_experiments[teacher_group][parameter_label].append(
                        metrics_path
                    )
                    print(f"Student guardado en: {model_output_path}")
                del train_loader
                del val_loader
            print(f"\nTeacher {teacher_id} terminado.")
            del teacher
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        print(f"\nConfiguración {configuration_name} terminada.")
    print("\n" + "=" * 70)
    print("TODOS LOS EXPERIMENTOS HAN TERMINADO")
    print("=" * 70)
    print("\nGenerando los cuatro paneles de teachers...")
    from graph_analysis.batch_analysis import generate_all_teacher_panels

    generate_all_teacher_panels(
        grouped_experiments=grouped_experiments,
        output_dir="graph_analysis/results",
    )
    print("\nTodos los paneles han sido generados.")


if __name__ == "__main__":
    experiment()
