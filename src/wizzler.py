import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_folder_durations(folder: str | Path, save_csv: str | Path | None = None) -> pd.DataFrame:
    """Parse pulse duration (FWHM and FTL) from all _SRSI_nums.txt files in a folder."""
    folder = Path(folder)
    files = sorted(folder.glob("*_SRSI_nums.txt"))
    if not files:
        raise FileNotFoundError(f"No _SRSI_nums.txt files found in {folder}")

    rows = []
    for i, path in enumerate(files, start=1):
        text = path.read_text(encoding="utf-8", errors="ignore")
        shot_id = path.name.replace("_SRSI_nums.txt", "")

        m_fwhm = re.search(r"Pulse duration FWHM\s*=\s*([-\d.]+)", text)
        m_ftl = re.search(r"FTL pulse duration FWHM\s*=\s*([-\d.]+)", text)
        m_ts = re.search(r"Time stamp\s*=\s*(.+)", text)

        rows.append({
            "shot": i,
            "shot_id": shot_id,
            "timestamp": m_ts.group(1).strip() if m_ts else "",
            "pulse_fwhm_fs": float(m_fwhm.group(1)) if m_fwhm else np.nan,
            "ftl_fwhm_fs": float(m_ftl.group(1)) if m_ftl else np.nan,
        })

    df = pd.DataFrame(rows)

    if save_csv is not None:
        out = Path(save_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return df


def plot_pulse_stability(
    df: pd.DataFrame, title: str = "Pulse Duration Stability", save_path: str | Path | None = None
) -> plt.Figure:
    """Plot shot-to-shot pulse duration with mean, std deviation, and stability (%) annotated."""
    y = df["pulse_fwhm_fs"].dropna()
    mean_fs = y.mean()
    std_fs = y.std()
    stability_pct = (std_fs / mean_fs) * 100.0  # Coefficient of variation (RMS stability)

    fig, ax = plt.subplots(figsize=(10, 4.8))

    # Measured pulse duration & FTL reference
    ax.plot(df["shot"], df["pulse_fwhm_fs"], "o-", color="tab:blue", lw=1.5, markersize=5, label="Measured FWHM")
    if "ftl_fwhm_fs" in df and df["ftl_fwhm_fs"].notna().any():
        ax.plot(df["shot"], df["ftl_fwhm_fs"], "--", color="tab:gray", alpha=0.7, lw=1.2, label="FTL FWHM")

    # Mean line & ±1 Std shaded band
    ax.axhline(mean_fs, color="tab:red", linestyle="-", lw=1.8, label=f"Mean = {mean_fs:.2f} fs")
    ax.axhspan(
        mean_fs - std_fs,
        mean_fs + std_fs,
        color="tab:red",
        alpha=0.15,
        label=f"±1 Std = ±{std_fs:.2f} fs",
    )

    # Stats callout box on the plot
    stats_text = (
        f"Shots: {len(y)}\n"
        f"Average: {mean_fs:.2f} fs\n"
        f"Std Dev: {std_fs:.2f} fs\n"
        f"Stability (Std/Mean): {stability_pct:.2f}%\n"
        f"Min / Max: {y.min():.1f} / {y.max():.1f} fs"
    )
    ax.text(
        0.02,
        0.96,
        stats_text,
        transform=ax.transAxes,
        fontsize=9.5,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="tab:red", alpha=0.9),
    )

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Shot Number")
    ax.set_ylabel("Pulse Duration FWHM (fs)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)

    return fig


def load_shot_log(excel_path: str | Path) -> pd.DataFrame:
    """Load the laser shot log Excel file, skipping the sub-header units row."""
    df = pd.read_excel(excel_path, sheet_name="Sheet1")
    # Drop row 0 (sub-headers/units where Time is NaT)
    df = df.iloc[1:].copy()
    df["Time"] = pd.to_datetime(df["Time"])
    df["attenuator"] = pd.to_numeric(df["MT/Line1/Attenuator"], errors="coerce").round(1)
    df = df.dropna(subset=["Time", "attenuator"]).sort_values("Time").reset_index(drop=True)
    return df


def parse_wizzler_timestamp(shot_id: str, text: str) -> pd.Timestamp:
    """Extract timestamp (with sub-second precision) from the Wizzler filename or file text."""
    # Filename format: YYYY-MM-DD_HH-MM-SS.ss
    m = re.match(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2}(?:\.\d+)?)", shot_id)
    if m:
        date_part, hh, mm, ss = m.groups()
        return pd.to_datetime(f"{date_part} {hh}:{mm}:{ss}")
    m_ts = re.search(r"Time stamp\s*=\s*(.+)", text)
    return pd.to_datetime(m_ts.group(1).strip())


def match_wizzler_with_log(
    wizzler_folder: str | Path,
    log_df: pd.DataFrame,
    max_diff_sec: float = 1.0,
    max_fwhm_fs: float | None = 200.0,
    save_csv: str | Path | None = None,
) -> pd.DataFrame:
    """
    Find all *_SRSI_nums.txt files recursively inside wizzler_folder,
    match each shot to the closest timestamp in log_df, alert if |dt| > max_diff_sec,
    and flag/filter shots with pulse_fwhm_fs > max_fwhm_fs.
    """
    folder = Path(wizzler_folder)
    files = sorted(folder.rglob("*_SRSI_nums.txt"))
    if not files:
        raise FileNotFoundError(f"No _SRSI_nums.txt files found under {folder}")

    rows = []

    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        shot_id = path.name.replace("_SRSI_nums.txt", "")
        wiz_time = parse_wizzler_timestamp(shot_id, text)

        m_fwhm = re.search(r"Pulse duration FWHM\s*=\s*([-\d.]+)", text)
        m_ftl = re.search(r"FTL pulse duration FWHM\s*=\s*([-\d.]+)", text)

        pulse_fwhm_fs = float(m_fwhm.group(1)) if m_fwhm else np.nan
        ftl_fwhm_fs = float(m_ftl.group(1)) if m_ftl else np.nan

        # Find nearest timestamp in log_df
        diffs_sec = np.abs((log_df["Time"] - wiz_time).dt.total_seconds().values)
        best_idx = int(np.argmin(diffs_sec))
        time_diff_sec = float((log_df.loc[best_idx, "Time"] - wiz_time).total_seconds())
        abs_diff_sec = abs(time_diff_sec)

        if abs_diff_sec > max_diff_sec:
            print(
                f"[ALERT] {shot_id}: closest log shot {log_df.loc[best_idx, 'Shot No']} "
                f"is {abs_diff_sec:.2f} s away (Wizzler={wiz_time}, Log={log_df.loc[best_idx, 'Time']})"
            )

        within_fwhm = True if max_fwhm_fs is None else ((pulse_fwhm_fs <= max_fwhm_fs) & (pulse_fwhm_fs > 5.0))

        rows.append({
            "subfolder": path.parent.name,
            "shot_id": shot_id,
            "wizzler_time": wiz_time,
            "log_shot_no": log_df.loc[best_idx, "Shot No"],
            "log_time": log_df.loc[best_idx, "Time"],
            "time_diff_sec": time_diff_sec,
            "within_1s": abs_diff_sec <= max_diff_sec,
            "valid_fwhm": within_fwhm,
            "attenuator": log_df.loc[best_idx, "attenuator"],
            "pulse_fwhm_fs": pulse_fwhm_fs,
            "ftl_fwhm_fs": ftl_fwhm_fs,
        })

    matched_df = pd.DataFrame(rows)

    if save_csv is not None:
        out = Path(save_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        matched_df.to_csv(out, index=False)

    return matched_df

def consecutive_stability_by_energy(
    df: pd.DataFrame,
    group_col: str = "attenuator",
    require_adjacent_log_shot: bool = True,
    save_csv: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate consecutive shot-to-shot pulse duration differences (delta_i = tau_i - tau_{i-1})
    within each laser energy setting.

    If require_adjacent_log_shot=True, only pairs where log_shot_no increments by 1
    (e.g., 001_0012 -> 001_0013) are included, preventing false jumps across filtered outliers
    or attenuator changes.
    Returns (pairs_df, summary_df).
    """
    work = df.sort_values("wizzler_time").copy()

    # Extract integer shot index from log_shot_no (e.g. '001_0042' -> 42)
    work["log_idx"] = (
        work["log_shot_no"]
        .astype(str)
        .str.extract(r"_(\d+)$")[0]
        .astype(float)
    )

    work["prev_attenuator"] = work[group_col].shift(1)
    work["prev_log_idx"] = work["log_idx"].shift(1)
    work["prev_fwhm_fs"] = work["pulse_fwhm_fs"].shift(1)
    work["prev_ftl_fs"] = work["ftl_fwhm_fs"].shift(1)

    # Keep only pairs within the same attenuator setting
    same_group = work[group_col] == work["prev_attenuator"]
    if require_adjacent_log_shot:
        is_consecutive = same_group & ((work["log_idx"] - work["prev_log_idx"]) == 1)
    else:
        is_consecutive = same_group

    pairs = work[is_consecutive].copy()
    pairs["delta_fwhm_fs"] = pairs["pulse_fwhm_fs"] - pairs["prev_fwhm_fs"]
    pairs["abs_delta_fwhm_fs"] = pairs["delta_fwhm_fs"].abs()
    pairs["rel_step_pct"] = (pairs["abs_delta_fwhm_fs"] / pairs["prev_fwhm_fs"]) * 100.0

    pairs["delta_ftl_fs"] = pairs["ftl_fwhm_fs"] - pairs["prev_ftl_fs"]
    pairs["abs_delta_ftl_fs"] = pairs["delta_ftl_fs"].abs()

    summary = (
        pairs.groupby(group_col)
        .agg(
            pairs=("delta_fwhm_fs", "count"),
            fwhm_median=("pulse_fwhm_fs", "median"),
            mean_abs_step_fs=("abs_delta_fwhm_fs", "mean"),
            median_abs_step_fs=("abs_delta_fwhm_fs", "median"),
            rms_step_fs=("delta_fwhm_fs", lambda s: float(np.sqrt(np.mean(s**2)))),
            step_q25_fs=("abs_delta_fwhm_fs", lambda s: float(np.percentile(s, 25))),
            step_q75_fs=("abs_delta_fwhm_fs", lambda s: float(np.percentile(s, 75))),
            mean_rel_step_pct=("rel_step_pct", "mean"),
            median_rel_step_pct=("rel_step_pct", "median"),
            ftl_median_abs_step_fs=("abs_delta_ftl_fs", "median"),
        )
        .reset_index()
    )

    if save_csv is not None:
        out = Path(save_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out, index=False)

    return pairs, summary