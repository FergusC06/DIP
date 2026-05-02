
from yolo26_benchmark_master import MODEL_NAME, DATASET_PATH, CONFIG, BENCHMARK_OPTIMIZERS_TO_RUN, OPTIMIZER_CONFIGS
from benchmark_common import run_benchmark_package

CUSTOM_OPTIMIZERS_TO_RUN = ["lambgcw"]
PROJECT_DIR = r"runs/lambgcw_vs_benchmarks"
SENSITIVITY_PLAN = {"lambgcw": {"trust_clip": [(0.01, 5.0), (0.01, 10.0), (0.1, 10.0)]}}

if __name__ == "__main__":
    run_benchmark_package(
        model_name=MODEL_NAME,
        dataset_path=DATASET_PATH,
        project_dir=PROJECT_DIR,
        config=CONFIG,
        benchmark_optimizers_to_run=BENCHMARK_OPTIMIZERS_TO_RUN,
        custom_optimizers_to_run=CUSTOM_OPTIMIZERS_TO_RUN,
        optimizer_configs=OPTIMIZER_CONFIGS,
        run_sensitivity_flag=True,
        sensitivity_plan=SENSITIVITY_PLAN,
    )
