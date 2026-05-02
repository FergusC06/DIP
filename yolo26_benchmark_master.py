
from benchmark_common import run_benchmark_package

MODEL_NAME = "yolo26n-seg.pt"
DATASET_PATH = r"White-Blood-Cell-3/data.yaml"
PROJECT_DIR = r"runs/final_optimizer_benchmark_master"

CONFIG = {
    "epochs": 30,
    "imgsz": 224,
    "batch": 32,
    "device": "cuda",
    "workers": 0,
    "patience": 20,
    "seed": [0, 1, 2],
    "deterministic": True,
    "verbose": True,
    "exist_ok": True,
}

# Member 1
BENCHMARK_OPTIMIZERS_TO_RUN = ["AdamW"]
CUSTOM_OPTIMIZERS_TO_RUN = []

# Member 2
# BENCHMARK_OPTIMIZERS_TO_RUN = ["RAdam"]
# CUSTOM_OPTIMIZERS_TO_RUN = []

# Member 3
# BENCHMARK_OPTIMIZERS_TO_RUN = []
# CUSTOM_OPTIMIZERS_TO_RUN = ["lambgcw"]

# Member 4
# BENCHMARK_OPTIMIZERS_TO_RUN = []
# CUSTOM_OPTIMIZERS_TO_RUN = ["medstable_adam"]

# BENCHMARK_OPTIMIZERS_TO_RUN = ["SGD", "MuSGD", "AdamW", "RAdam"]
# CUSTOM_OPTIMIZERS_TO_RUN = ["lambgcw", "medstable_adam"]

# BENCHMARK_OPTIMIZERS_TO_RUN = ["SGD", "MuSGD", "Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSProp"]
# CUSTOM_OPTIMIZERS_TO_RUN = [
#     "orthomuonw", "lookaheadadamw_gc_agc", "scaleawaresgdw", "curvatureawareadamp",
#     "focalmomentumsgd", "rangermuonlite", "adaptiverangermuonlitepp", "liontrustw",
#     "spectralsgdw", "lambgcw", "gradshift_muadam", "texadam_trust", "medstable_adam",
#     "lossswitch_muadam", "layertrust_scaleadam", "consensusdrift_adam",
# ]

OPTIMIZER_CONFIGS = {
    "SGD": {"optimizer": "SGD", "lr0": 0.01, "lrf": 0.01, "momentum": 0.937, "weight_decay": 5e-4},
    "MuSGD": {"optimizer": "MuSGD", "lr0": 0.01, "lrf": 0.01, "momentum": 0.94, "weight_decay": 5e-4},
    "Adam": {"optimizer": "Adam", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 5e-4},
    "Adamax": {"optimizer": "Adamax", "lr0": 0.002, "lrf": 0.01, "momentum": 0.9, "weight_decay": 5e-4},
    "AdamW": {"optimizer": "AdamW", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-3},
    "NAdam": {"optimizer": "NAdam", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 5e-4},
    "RAdam": {"optimizer": "RAdam", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 5e-4},
    "RMSProp": {"optimizer": "RMSProp", "lr0": 0.01, "lrf": 0.01, "momentum": 0.9, "weight_decay": 5e-4},
    "orthomuonw": {"optimizer": "orthomuonw", "lr0": 0.01, "lrf": 0.01, "momentum": 0.9, "weight_decay": 5e-4, "muon_ratio": 0.2, "ns_steps": 5, "nesterov": True},
    "lookaheadadamw_gc_agc": {"optimizer": "lookaheadadamw_gc_agc", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "agc_clip": 0.01, "lookahead_k": 5, "lookahead_alpha": 0.5, "gc": True},
    "scaleawaresgdw": {"optimizer": "scaleawaresgdw", "lr0": 0.01, "lrf": 0.01, "momentum": 0.9, "weight_decay": 5e-4, "trust_clip": (0.01, 10.0), "gamma": 0.5, "ref_numel": 1e6, "nesterov": True},
    "curvatureawareadamp": {"optimizer": "curvatureawareadamp", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "delta": 0.1, "wd_ratio": 0.1, "agc_clip": 0.01},
    "focalmomentumsgd": {"optimizer": "focalmomentumsgd", "lr0": 0.01, "lrf": 0.01, "momentum": 0.9, "weight_decay": 5e-4, "gamma": 2.0, "ema_beta": 0.9, "scale_clip": (0.5, 2.0), "nesterov": True},
    "rangermuonlite": {"optimizer": "rangermuonlite", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "alpha": 0.5, "k": 5, "muon_ratio": 0.1, "ns_steps": 5},
    "adaptiverangermuonlitepp": {"optimizer": "adaptiverangermuonlitepp", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.95, 0.999), "eps": 1e-8, "alpha": 0.5, "k": 5, "muon_ratio": 0.2, "ns_steps": 3, "total_steps": 5000, "muon_min_ratio": 0.05, "alpha_max": 0.8, "k_max": 10, "beta1_min": 0.85, "adapt_beta1": True, "adapt_muon": True, "adapt_alpha": True, "adapt_k": True, "grad_ema_beta": 0.95, "noise_beta": 0.90, "noise_threshold": 1.50, "stability_eps": 1e-8, "muon_boost": 1.05, "muon_decay": 0.98, "agc_clip": None, "agc_eps": 1e-3},
    "liontrustw": {"optimizer": "liontrustw", "lr0": 0.0002, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.95, 0.98), "trust_clip": (0.25, 4.0), "agc_clip": 0.01, "eps": 1e-8},
    "spectralsgdw": {"optimizer": "spectralsgdw", "lr0": 0.01, "lrf": 0.01, "momentum": 0.9, "weight_decay": 5e-4, "nesterov": True, "power_iters": 1, "spectral_scale": 1.0, "eps": 1e-8},
    "lambgcw": {"optimizer": "lambgcw", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-6, "trust_clip": (0.01, 10.0), "gc": True, "agc_clip": 0.01},
    "gradshift_muadam": {"optimizer": "gradshift_muadam", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "shift_scale": 0.15, "muon_ratio": 0.10, "ns_steps": 5},
    "texadam_trust": {"optimizer": "texadam_trust", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "texture_gamma": 0.5, "trust_clip": (0.1, 10.0), "agc_clip": 0.01},
    "medstable_adam": {"optimizer": "medstable_adam", "lr0": 0.0008, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "stability_beta": 0.95, "stability_scale": 0.5, "agc_clip": 0.01},
    "lossswitch_muadam": {"optimizer": "lossswitch_muadam", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "switch_beta": 0.95, "loss_threshold": 0.02, "muon_ratio": 0.12, "ns_steps": 5},
    "layertrust_scaleadam": {"optimizer": "layertrust_scaleadam", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "trust_clip": (0.05, 10.0), "gamma": 0.5, "ref_numel": 1e6},
    "consensusdrift_adam": {"optimizer": "consensusdrift_adam", "lr0": 0.001, "lrf": 0.01, "momentum": 0.9, "weight_decay": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "rho": 0.05, "consensus_beta": 0.9, "drift_eps": 1e-8},
}

SENSITIVITY_PLAN = {
    "gradshift_muadam": {"shift_scale": [0.10, 0.15, 0.20]},
    "texadam_trust": {"texture_gamma": [0.25, 0.50, 0.75]},
    "consensusdrift_adam": {"rho": [0.01, 0.05, 0.10]},
}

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
