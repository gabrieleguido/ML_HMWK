from normalize_data import load_all_preprocessed, check_ffnn_implementation

datasets = load_all_preprocessed()

ffnn_check_results = {}

for dataset_name, splits in datasets.items():
    ffnn_check_results[dataset_name] = {}
    for split_name in ("train", "val", "test"):
        ffnn_check_results[dataset_name][split_name] = check_ffnn_implementation(
            X_sample=splits[f"X_{split_name}"],
            y_sample=splits[f"y_{split_name}"],
            h=16,
            seed=0,
            step=0.05,
            n_check=10,
            debug=False
        )