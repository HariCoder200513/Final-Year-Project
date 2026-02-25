import argparse
import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import SplineTransformer, StandardScaler
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable


@dataclass
class FeaturePipeline:
    spline: SplineTransformer
    scaler: StandardScaler


def pirads_transform(pirads: np.ndarray) -> np.ndarray:
    p = pirads.reshape(-1, 1)
    p3 = (p == 3).astype(float)
    p4 = (p == 4).astype(float)
    p5 = (p >= 5).astype(float)
    return np.hstack([p3, p4, p5])


def build_features(df: pd.DataFrame, spline: SplineTransformer = None, fit: bool = False) -> Tuple[np.ndarray, SplineTransformer]:
    age = df["age"].values.reshape(-1, 1)
    psa = df["PSA"].values.reshape(-1, 1)
    pv = df["PV"].values.reshape(-1, 1)
    pirads = df["PIRADS"].values

    if fit:
        spline = SplineTransformer(degree=3, n_knots=5)
        psa_basis = spline.fit_transform(psa)
    else:
        psa_basis = spline.transform(psa)

    pirads_basis = pirads_transform(pirads)
    x = np.hstack([age, psa_basis, pv, pirads_basis])
    return x, spline


def fit_pipeline(train_df: pd.DataFrame) -> FeaturePipeline:
    x_raw, spline = build_features(train_df, fit=True)
    scaler = StandardScaler()
    scaler.fit(x_raw)
    return FeaturePipeline(spline=spline, scaler=scaler)


def transform_with_pipeline(df: pd.DataFrame, pipe: FeaturePipeline) -> np.ndarray:
    x_raw, _ = build_features(df, spline=pipe.spline, fit=False)
    return pipe.scaler.transform(x_raw)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train_logreg_gd(
    x: np.ndarray,
    y: np.ndarray,
    epochs: int = 300,
    lr: float = 0.05,
    l2: float = 1e-4,
    init_w: np.ndarray = None,
    init_b: float = 0.0,
) -> Tuple[np.ndarray, float]:
    d = x.shape[1]
    w = np.zeros(d) if init_w is None else init_w.copy()
    b = float(init_b)

    for _ in range(epochs):
        p = sigmoid(x @ w + b)
        diff = p - y
        grad_w = (x.T @ diff) / len(y) + l2 * w
        grad_b = float(np.mean(diff))
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def fedavg_train(
    train_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    rounds: int = 20,
    local_epochs: int = 20,
    lr: float = 0.05,
    l2: float = 1e-4,
) -> Tuple[np.ndarray, float]:
    first = next(iter(train_sets.values()))
    d = first[0].shape[1]
    w = np.zeros(d)
    b = 0.0

    for _ in range(rounds):
        local_ws = []
        local_bs = []
        sizes = []
        for xk, yk in train_sets.values():
            wk, bk = train_logreg_gd(xk, yk, epochs=local_epochs, lr=lr, l2=l2, init_w=w, init_b=b)
            local_ws.append(wk)
            local_bs.append(bk)
            sizes.append(len(yk))
        sizes_np = np.asarray(sizes, dtype=float)
        weights = sizes_np / sizes_np.sum()
        w = np.sum(np.stack([weights[i] * local_ws[i] for i in range(len(local_ws))]), axis=0)
        b = float(np.sum(np.asarray(local_bs) * weights))
    return w, b


def predict_proba(x: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return sigmoid(x @ w + b)


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, p))


def split_hospitals(data: Dict[str, pd.DataFrame], rep_seed: int, test_size: float = 0.2):
    split = {}
    for h, df in data.items():
        x = df.drop(columns=["sig_cancer"])
        y = df["sig_cancer"].astype(int).values
        x_tr, x_te, y_tr, y_te = train_test_split(
            x, y, test_size=test_size, random_state=rep_seed, stratify=y
        )
        split[h] = {
            "train_df": x_tr.reset_index(drop=True),
            "test_df": x_te.reset_index(drop=True),
            "y_train": y_tr,
            "y_test": y_te,
            "full_df": x.reset_index(drop=True),
            "y_full": y,
            "n_total": len(df),
        }
    return split


def matrix_to_df(mat: np.ndarray, rows: List[str], cols: List[str]) -> pd.DataFrame:
    return pd.DataFrame(mat, index=rows, columns=cols)


def compute_av_metrics(diag_values: np.ndarray, col_weights: np.ndarray) -> Dict[str, float]:
    av_h = float(np.nanmean(diag_values))
    av_w = float(np.nansum(diag_values * col_weights) / np.nansum(col_weights))
    av_diag = av_h
    return {"AV-H": av_h, "AV-W": av_w, "AV-DIAG": av_diag}


def bootstrap_ci_mean(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 123) -> Tuple[float, float]:
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(vals, size=len(vals), replace=True)
        means.append(np.mean(sample))
    lo = float(np.percentile(means, 100 * (alpha / 2)))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return lo, hi


def paired_permutation_pvalue(x: np.ndarray, y: np.ndarray, n_perm: int = 2000, seed: int = 123) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    d = x[mask] - y[mask]
    if len(d) == 0:
        return np.nan
    obs = abs(np.mean(d))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm_means = np.abs(np.mean(signs * d, axis=1))
    p = (np.sum(perm_means >= obs) + 1) / (n_perm + 1)
    return float(p)


def run_matrices(
    data: Dict[str, pd.DataFrame],
    repetitions: int,
    rounds: int,
    local_epochs: int,
    lr: float,
    out_dir: str,
    ci_bootstraps: int = 1000,
    perm_tests: int = 2000,
    show_progress: bool = True,
):
    hospitals = list(data.keys())
    h_idx = {h: i for i, h in enumerate(hospitals)}
    n_h = len(hospitals)

    local_mat_sum = np.zeros((n_h, n_h))
    local_mat_cnt = np.zeros((n_h, n_h))
    cen_diag = []
    fl_diag = []
    fr_diag = {h: [] for h in hospitals}
    local_diag_runs = []
    fr_diag_runs = []

    for rep in tqdm(range(repetitions), desc="Matrix reps", disable=not show_progress):
        split = split_hospitals(data, rep_seed=1000 + rep, test_size=0.2)
        col_weights = np.array([split[h]["n_total"] for h in hospitals], dtype=float)
        rep_local_diag = []

        # Local matrix (rows: train hospital model, cols: test hospital)
        for h_train in hospitals:
            train_pack = split[h_train]
            train_df = train_pack["train_df"].copy()
            train_df["sig_cancer"] = train_pack["y_train"]
            pipe = fit_pipeline(train_df)
            x_train = transform_with_pipeline(train_pack["train_df"], pipe)
            y_train = train_pack["y_train"]
            w, b = train_logreg_gd(x_train, y_train, epochs=300, lr=lr)

            for h_test in hospitals:
                test_pack = split[h_test]
                x_test = transform_with_pipeline(test_pack["test_df"], pipe)
                auc = safe_auc(test_pack["y_test"], predict_proba(x_test, w, b))
                if not np.isnan(auc):
                    i, j = h_idx[h_train], h_idx[h_test]
                    local_mat_sum[i, j] += auc
                    local_mat_cnt[i, j] += 1
                if h_test == h_train:
                    rep_local_diag.append(auc)

        # Centralized and FL on all hospitals; evaluate diagonal only
        comb_train = []
        for h in hospitals:
            d = split[h]["train_df"].copy()
            d["sig_cancer"] = split[h]["y_train"]
            comb_train.append(d)
        comb_train_df = pd.concat(comb_train, ignore_index=True)
        global_pipe = fit_pipeline(comb_train_df)

        fed_sets = {}
        for h in hospitals:
            xh = transform_with_pipeline(split[h]["train_df"], global_pipe)
            fed_sets[h] = (xh, split[h]["y_train"])
        w_fl, b_fl = fedavg_train(fed_sets, rounds=rounds, local_epochs=local_epochs, lr=lr)

        x_all = transform_with_pipeline(comb_train_df.drop(columns=["sig_cancer"]), global_pipe)
        y_all = comb_train_df["sig_cancer"].astype(int).values
        w_c, b_c = train_logreg_gd(x_all, y_all, epochs=400, lr=lr)

        rep_cen_diag = []
        rep_fl_diag = []
        for h in hospitals:
            x_te = transform_with_pipeline(split[h]["test_df"], global_pipe)
            y_te = split[h]["y_test"]
            rep_cen_diag.append(safe_auc(y_te, predict_proba(x_te, w_c, b_c)))
            rep_fl_diag.append(safe_auc(y_te, predict_proba(x_te, w_fl, b_fl)))
        cen_diag.append(rep_cen_diag)
        fl_diag.append(rep_fl_diag)
        local_diag_runs.append(rep_local_diag)

        # FR (LSO style): exclude each hospital, train on others, test on full excluded hospital
        rep_fr_diag = []
        for h_out in hospitals:
            others = [h for h in hospitals if h != h_out]
            train_rows = []
            for h in others:
                d = split[h]["train_df"].copy()
                d["sig_cancer"] = split[h]["y_train"]
                train_rows.append(d)
            train_df = pd.concat(train_rows, ignore_index=True)
            fr_pipe = fit_pipeline(train_df)

            fr_sets = {}
            for h in others:
                fr_sets[h] = (transform_with_pipeline(split[h]["train_df"], fr_pipe), split[h]["y_train"])
            w_fr, b_fr = fedavg_train(fr_sets, rounds=rounds, local_epochs=local_epochs, lr=lr)

            x_full = transform_with_pipeline(split[h_out]["full_df"], fr_pipe)
            auc_fr = safe_auc(split[h_out]["y_full"], predict_proba(x_full, w_fr, b_fr))
            if not np.isnan(auc_fr):
                fr_diag[h_out].append(auc_fr)
            rep_fr_diag.append(auc_fr)
        fr_diag_runs.append(rep_fr_diag)


    local_avg = np.divide(local_mat_sum, local_mat_cnt, out=np.full_like(local_mat_sum, np.nan), where=local_mat_cnt > 0)
    local_df = matrix_to_df(local_avg, hospitals, hospitals)
    local_df.to_csv(os.path.join(out_dir, "local_cross_eval_matrix.csv"))

    local_diag_runs_np = np.asarray(local_diag_runs, dtype=float)
    cen_diag_np = np.asarray(cen_diag, dtype=float)
    fl_diag_np = np.asarray(fl_diag, dtype=float)
    fr_diag_runs_np = np.asarray(fr_diag_runs, dtype=float)
    fr_diag_np = np.array([np.nanmean(fr_diag[h]) if fr_diag[h] else np.nan for h in hospitals], dtype=float)
    weights = np.array([len(data[h]) for h in hospitals], dtype=float)

    multi_df = pd.DataFrame(
        {
            "Hospital": hospitals,
            "Centralized": np.nanmean(cen_diag_np, axis=0),
            "FL": np.nanmean(fl_diag_np, axis=0),
            "FR_LSO": fr_diag_np,
        }
    )
    multi_df.to_csv(os.path.join(out_dir, "multi_hospital_diagonal.csv"), index=False)

    local_diag = np.diag(local_avg)
    strategy_df = pd.DataFrame(
        {
            "Hospital": hospitals,
            "Local": local_diag,
            "FL": np.nanmean(fl_diag_np, axis=0),
            "FR_LSO": fr_diag_np,
        }
    )
    strategy_df.to_csv(os.path.join(out_dir, "strategy_comparison_by_hospital.csv"), index=False)

    summary = {
        "Local": compute_av_metrics(np.diag(local_avg), weights),
        "Centralized": compute_av_metrics(np.nanmean(cen_diag_np, axis=0), weights),
        "FL": compute_av_metrics(np.nanmean(fl_diag_np, axis=0), weights),
        "FR_LSO": compute_av_metrics(fr_diag_np, weights),
    }
    pd.DataFrame(summary).T.to_csv(os.path.join(out_dir, "av_metrics_summary.csv"))

    plt.figure(figsize=(10, 8))
    sns.heatmap(local_df, annot=True, fmt=".3f", cmap="YlGnBu")
    plt.title("Single-Hospital Learning Matrix (Local)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "local_cross_eval_matrix.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(12, 6))
    plot_df = multi_df.set_index("Hospital")
    plot_df.plot(kind="bar", figsize=(12, 6))
    plt.ylabel("AUC")
    plt.title("Multi-Hospital Diagonal Comparison")
    plt.ylim(0.5, 1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "multi_hospital_diagonal.png"), dpi=300)
    plt.close()

    # Explicit Local vs FL vs FR comparison visualization
    plt.figure(figsize=(12, 6))
    strategy_plot = strategy_df.set_index("Hospital")
    strategy_plot.plot(kind="bar", figsize=(12, 6), color=["#d62728", "#1f77b4", "#2ca02c"])
    plt.ylabel("AUC")
    plt.title("Local vs Federated vs Free-Riding (Per Hospital)")
    plt.ylim(0.5, 1.0)
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "strategy_comparison_by_hospital.png"), dpi=300)
    plt.close()

    overall_means = strategy_df[["Local", "FL", "FR_LSO"]].mean()
    overall_out = pd.DataFrame({"Strategy": overall_means.index, "Mean_AUC": overall_means.values})
    overall_out.to_csv(os.path.join(out_dir, "strategy_comparison_overall.csv"), index=False)

    plt.figure(figsize=(7, 5))
    sns.barplot(
        data=overall_out,
        x="Strategy",
        y="Mean_AUC",
        hue="Strategy",
        dodge=False,
        legend=False,
        palette=["#d62728", "#1f77b4", "#2ca02c"],
    )
    plt.title("Overall Mean AUC: Local vs FL vs FR")
    plt.ylim(0.5, 1.0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "strategy_comparison_overall.png"), dpi=300)
    plt.close()

    # Uncertainty summary (overall across repetitions)
    overall_runs = pd.DataFrame(
        {
            "Local": np.nanmean(local_diag_runs_np, axis=1),
            "FL": np.nanmean(fl_diag_np, axis=1),
            "FR_LSO": np.nanmean(fr_diag_runs_np, axis=1),
        }
    )
    uncertainty_overall = []
    for strat in ["Local", "FL", "FR_LSO"]:
        vals = overall_runs[strat].values
        lo, hi = bootstrap_ci_mean(vals, n_boot=ci_bootstraps, seed=123)
        uncertainty_overall.append(
            {
                "Strategy": strat,
                "Mean_AUC": float(np.nanmean(vals)),
                "Std_AUC": float(np.nanstd(vals, ddof=1)),
                "CI95_Lower": lo,
                "CI95_Upper": hi,
                "N_Repetitions": int(np.sum(~np.isnan(vals))),
            }
        )
    pd.DataFrame(uncertainty_overall).to_csv(os.path.join(out_dir, "uncertainty_overall.csv"), index=False)

    # Uncertainty by hospital
    uncertainty_hosp_rows = []
    for i, h in enumerate(hospitals):
        hospital_series = {
            "Local": local_diag_runs_np[:, i],
            "FL": fl_diag_np[:, i],
            "FR_LSO": fr_diag_runs_np[:, i],
        }
        for strat, vals in hospital_series.items():
            lo, hi = bootstrap_ci_mean(vals, n_boot=ci_bootstraps, seed=123 + i)
            uncertainty_hosp_rows.append(
                {
                    "Hospital": h,
                    "Strategy": strat,
                    "Mean_AUC": float(np.nanmean(vals)),
                    "Std_AUC": float(np.nanstd(vals, ddof=1)),
                    "CI95_Lower": lo,
                    "CI95_Upper": hi,
                    "N_Repetitions": int(np.sum(~np.isnan(vals))),
                }
            )
    pd.DataFrame(uncertainty_hosp_rows).to_csv(os.path.join(out_dir, "uncertainty_by_hospital.csv"), index=False)

    # Significance tests (paired permutation on repetition-level AUCs)
    comparisons = [("FL", "Local"), ("FR_LSO", "FL"), ("FR_LSO", "Local")]
    sig_rows = []
    for i, h in enumerate(hospitals):
        vals = {
            "Local": local_diag_runs_np[:, i],
            "FL": fl_diag_np[:, i],
            "FR_LSO": fr_diag_runs_np[:, i],
        }
        for a, b in comparisons:
            diff = vals[a] - vals[b]
            lo, hi = bootstrap_ci_mean(diff, n_boot=ci_bootstraps, seed=777 + i)
            pval = paired_permutation_pvalue(vals[a], vals[b], n_perm=perm_tests, seed=2025 + i)
            sig_rows.append(
                {
                    "Hospital": h,
                    "Comparison": f"{a}_minus_{b}",
                    "Mean_Diff_AUC": float(np.nanmean(diff)),
                    "Diff_CI95_Lower": lo,
                    "Diff_CI95_Upper": hi,
                    "Permutation_PValue": pval,
                    "N_Repetitions": int(np.sum(~np.isnan(diff))),
                }
            )
    pd.DataFrame(sig_rows).to_csv(os.path.join(out_dir, "significance_by_hospital.csv"), index=False)

    sig_overall_rows = []
    for a, b in comparisons:
        diff = overall_runs[a].values - overall_runs[b].values
        lo, hi = bootstrap_ci_mean(diff, n_boot=ci_bootstraps, seed=404)
        pval = paired_permutation_pvalue(overall_runs[a].values, overall_runs[b].values, n_perm=perm_tests, seed=505)
        sig_overall_rows.append(
            {
                "Comparison": f"{a}_minus_{b}",
                "Mean_Diff_AUC": float(np.nanmean(diff)),
                "Diff_CI95_Lower": lo,
                "Diff_CI95_Upper": hi,
                "Permutation_PValue": pval,
                "N_Repetitions": int(np.sum(~np.isnan(diff))),
            }
        )
    pd.DataFrame(sig_overall_rows).to_csv(os.path.join(out_dir, "significance_overall.csv"), index=False)


def run_size_sweep(
    data: Dict[str, pd.DataFrame],
    repetitions: int,
    rounds: int,
    local_epochs: int,
    lr: float,
    max_size: int,
    step: int,
    out_dir: str,
    show_progress: bool = True,
):
    hospitals = list(data.keys())
    sizes = list(range(20, max_size + 1, step))
    rows = []

    for h_target in tqdm(hospitals, desc="Hospitals (size sweep)", disable=not show_progress):
        n_total = len(data[h_target])
        if int(0.8 * n_total) < 20:
            continue

        valid_sizes = [s for s in sizes if s <= int(0.8 * n_total)]
        for s in tqdm(valid_sizes, desc=f"{h_target} sizes", leave=False, disable=not show_progress):
            auc_local_all = []
            auc_fl_all = []
            auc_fr_all = []
            for rep in range(repetitions):
                split = split_hospitals(data, rep_seed=9000 + rep, test_size=0.2)
                target = split[h_target]

                idx = np.random.default_rng(12345 + rep + s).choice(len(target["y_train"]), size=s, replace=False)
                target_sub_df = target["train_df"].iloc[idx].reset_index(drop=True)
                target_sub_y = target["y_train"][idx]

                # Local
                train_df_local = target_sub_df.copy()
                train_df_local["sig_cancer"] = target_sub_y
                pipe_local = fit_pipeline(train_df_local)
                x_loc_tr = transform_with_pipeline(target_sub_df, pipe_local)
                w_l, b_l = train_logreg_gd(x_loc_tr, target_sub_y, epochs=300, lr=lr)
                x_loc_te = transform_with_pipeline(target["test_df"], pipe_local)
                auc_local_all.append(safe_auc(target["y_test"], predict_proba(x_loc_te, w_l, b_l)))

                # FL (target contributes only s samples)
                train_rows = []
                fed_sets_raw = {}
                for h in hospitals:
                    if h == h_target:
                        d = target_sub_df.copy()
                        y = target_sub_y
                    else:
                        d = split[h]["train_df"].copy()
                        y = split[h]["y_train"]
                    d2 = d.copy()
                    d2["sig_cancer"] = y
                    train_rows.append(d2)
                    fed_sets_raw[h] = (d, y)
                global_train_df = pd.concat(train_rows, ignore_index=True)
                pipe_fl = fit_pipeline(global_train_df)
                fed_sets = {h: (transform_with_pipeline(d, pipe_fl), y) for h, (d, y) in fed_sets_raw.items()}
                w_f, b_f = fedavg_train(fed_sets, rounds=rounds, local_epochs=local_epochs, lr=lr)
                x_fl_te = transform_with_pipeline(target["test_df"], pipe_fl)
                auc_fl_all.append(safe_auc(target["y_test"], predict_proba(x_fl_te, w_f, b_f)))

                # FR (exclude target)
                fr_rows = []
                fr_raw = {}
                for h in hospitals:
                    if h == h_target:
                        continue
                    d = split[h]["train_df"].copy()
                    y = split[h]["y_train"]
                    d2 = d.copy()
                    d2["sig_cancer"] = y
                    fr_rows.append(d2)
                    fr_raw[h] = (d, y)
                fr_train_df = pd.concat(fr_rows, ignore_index=True)
                pipe_fr = fit_pipeline(fr_train_df)
                fr_sets = {h: (transform_with_pipeline(d, pipe_fr), y) for h, (d, y) in fr_raw.items()}
                w_r, b_r = fedavg_train(fr_sets, rounds=rounds, local_epochs=local_epochs, lr=lr)
                x_fr_te = transform_with_pipeline(target["test_df"], pipe_fr)
                auc_fr_all.append(safe_auc(target["y_test"], predict_proba(x_fr_te, w_r, b_r)))

            rows.append(
                {
                    "hospital": h_target,
                    "train_size": s,
                    "local_auc": float(np.nanmean(auc_local_all)),
                    "fl_auc": float(np.nanmean(auc_fl_all)),
                    "fr_auc": float(np.nanmean(auc_fr_all)),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "size_sweep_results.csv"), index=False)

    plt.figure(figsize=(12, 8))
    for h in sorted(df["hospital"].unique()):
        d = df[df["hospital"] == h].sort_values("train_size")
        plt.plot(d["train_size"], d["local_auc"], color="tab:red", alpha=0.25)
        plt.plot(d["train_size"], d["fl_auc"], color="tab:blue", alpha=0.25)
        plt.plot(d["train_size"], d["fr_auc"], color="tab:green", alpha=0.25)

    avg = df.groupby("train_size", as_index=False)[["local_auc", "fl_auc", "fr_auc"]].mean()
    plt.plot(avg["train_size"], avg["local_auc"], color="tab:red", linewidth=3, label="Local (avg)")
    plt.plot(avg["train_size"], avg["fl_auc"], color="tab:blue", linewidth=3, label="FL (avg)")
    plt.plot(avg["train_size"], avg["fr_auc"], color="tab:green", linewidth=3, linestyle="--", label="FR/LSO (avg)")
    plt.xlabel("Training Samples in Target Hospital")
    plt.ylabel("AUC")
    plt.ylim(0.5, 1.0)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.title("Effect of Varying Training Size on Local-Test AUC")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "size_sweep_curves.png"), dpi=300)
    plt.close()

    diff = avg.copy()
    diff["Local_minus_FL"] = diff["local_auc"] - diff["fl_auc"]
    diff["FL_minus_FR"] = diff["fl_auc"] - diff["fr_auc"]
    diff[["train_size", "Local_minus_FL", "FL_minus_FR"]].to_csv(
        os.path.join(out_dir, "size_sweep_differences.csv"), index=False
    )

    # Long-form strategy visualization across all sweep points
    long_df = df.melt(
        id_vars=["hospital", "train_size"],
        value_vars=["local_auc", "fl_auc", "fr_auc"],
        var_name="strategy",
        value_name="auc",
    )
    long_df["strategy"] = long_df["strategy"].map(
        {"local_auc": "Local", "fl_auc": "FL", "fr_auc": "FR_LSO"}
    )
    long_df.to_csv(os.path.join(out_dir, "size_sweep_strategy_long.csv"), index=False)

    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=long_df,
        x="strategy",
        y="auc",
        hue="strategy",
        dodge=False,
        legend=False,
        palette=["#d62728", "#1f77b4", "#2ca02c"],
    )
    plt.title("Distribution of AUC Across Size Sweep")
    plt.ylim(0.5, 1.0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "size_sweep_strategy_boxplot.png"), dpi=300)
    plt.close()


def load_filtered_data(data_path: str, exclude: List[str]) -> Dict[str, pd.DataFrame]:
    with open(data_path, "rb") as f:
        raw = pickle.load(f)

    out = {}
    for h, arr in raw.items():
        if h in exclude:
            continue
        df = pd.DataFrame(arr)
        if "sig_cancer" not in df.columns:
            continue
        if df["sig_cancer"].nunique() < 2:
            continue
        out[h] = df
    return out


def main():
    parser = argparse.ArgumentParser(description="Paper-aligned FL/FR/LSO evaluation")
    parser.add_argument("--data", default="data/data.pkl")
    parser.add_argument("--out", default="paper_results")
    parser.add_argument("--matrix-reps", type=int, default=200)
    parser.add_argument("--size-reps", type=int, default=200)
    parser.add_argument("--fed-rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--max-size", type=int, default=400)
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--include-turkey-finland", action="store_true")
    parser.add_argument("--ci-bootstraps", type=int, default=1000)
    parser.add_argument("--perm-tests", type=int, default=2000)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    exclude = [] if args.include_turkey_finland else ["Turkey", "Finland"]
    data = load_filtered_data(args.data, exclude=exclude)
    if len(data) < 2:
        raise ValueError("Need at least two valid hospitals after filtering.")

    print(f"Using hospitals ({len(data)}): {list(data.keys())}")
    print("Running matrix experiments...")
    run_matrices(
        data=data,
        repetitions=args.matrix_reps,
        rounds=args.fed_rounds,
        local_epochs=args.local_epochs,
        lr=args.lr,
        out_dir=args.out,
        ci_bootstraps=args.ci_bootstraps,
        perm_tests=args.perm_tests,
        show_progress=not args.no_progress,
    )

    print("Running size sweep...")
    run_size_sweep(
        data=data,
        repetitions=args.size_reps,
        rounds=args.fed_rounds,
        local_epochs=args.local_epochs,
        lr=args.lr,
        max_size=args.max_size,
        step=args.step,
        out_dir=args.out,
        show_progress=not args.no_progress,
    )

    print(f"Done. Results saved in: {args.out}")


if __name__ == "__main__":
    main()
