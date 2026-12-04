
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import numpy as np
import pandas as pd
import os
import time
import scipy.stats as sp
from celerite2 import terms, GaussianProcess
import matplotlib.pyplot as plt




def read_fits_file(file_path):
    """读取 FITS 文件并清理 NaN、Inf 和离群点"""

    with fits.open(file_path) as hdul:
        data = hdul[1].data

        time = np.asarray(data["TIME"])
        flux = np.asarray(data["PDCSAP_FLUX"])
        flux_err = np.asarray(data["PDCSAP_FLUX_ERR"])

    # 删除 NaN、Inf 和无效误差
    mask = (
        np.isfinite(time)
        & np.isfinite(flux)
        & np.isfinite(flux_err)
        & (flux_err > 0)
    )

    time = time[mask]
    flux = flux[mask]
    flux_err = flux_err[mask]

    # MAD + DBSCAN
    time, flux, flux_err = clean_outliers_auto_eps(
        time, flux, flux_err
    )

    return time, flux, flux_err




def preprocess_fits(file_path, max_points=None):
    """
    Load and preprocess FITS data:
    - Read cleaned data
    - Optionally truncate to max_points
    - Center flux
    - Preserve flux measurement errors
    """

    # Read cleaned FITS data
    time_data, flux_data, flux_error_data = read_fits_file(file_path)

    # Optionally truncate
    if max_points is not None:
        time_data = time_data[:max_points]
        flux_data = flux_data[:max_points]
        flux_error_data = flux_error_data[:max_points]



    return (
        time_data,
        flux_data,
        flux_error_data,
    )



import numpy as np


def remove_gaps_from_gp(ori_time, gpr_time, gpr_flux, gpr_var, gap_factor=10.0):
    """
    Detect large gaps in original data and remove GP predictions
    and their variances inside those gaps.

    Parameters
    ----------
    ori_time : np.ndarray
        Original observation times (sorted).
    gpr_time : np.ndarray
        GP prediction time grid.
    gpr_flux : np.ndarray
        GP predicted mean flux.
    gpr_var : np.ndarray
        GP posterior variance.
    gap_factor : float
        Gap threshold multiplier (default=10).

    Returns
    -------
    gpr_time_clean : np.ndarray
        GP time grid after removing gaps.
    gpr_flux_clean : np.ndarray
        GP mean after removing gaps.
    gpr_var_clean : np.ndarray
        GP variance after removing gaps.
    """

    ori_time = np.asarray(ori_time)
    gpr_time = np.asarray(gpr_time)
    gpr_flux = np.asarray(gpr_flux)
    gpr_var = np.asarray(gpr_var)

    # Ensure GP arrays have matching lengths
    if not (len(gpr_time) == len(gpr_flux) == len(gpr_var)):
        raise ValueError(
            "GP time, flux and variance must have the same length."
        )

    # Step 1: Detect gaps
    time_diff = np.diff(ori_time)
    median_step = np.median(time_diff)
    gap_threshold = gap_factor * median_step

    gap_indices = np.where(time_diff > gap_threshold)[0]

    # Step 2: Build mask
    mask = np.ones_like(gpr_time, dtype=bool)

    for idx in gap_indices:
        gap_start = ori_time[idx]
        gap_end = ori_time[idx + 1]

        mask &= ~(
            (gpr_time > gap_start) &
            (gpr_time < gap_end)
        )

    # Step 3: Apply the SAME mask to all GP arrays
    gpr_time_clean = gpr_time[mask]
    gpr_flux_clean = gpr_flux[mask]
    gpr_var_clean = gpr_var[mask]

    # Logging
    print(f"⚡ Detected {len(gap_indices)} gaps")
    print(
        f"🗑️ Removed {len(gpr_time) - len(gpr_time_clean)} "
        f"points inside gaps, remaining {len(gpr_time_clean)} points."
    )

    return gpr_time_clean, gpr_flux_clean, gpr_var_clean



def estimate_eps(X_scaled, k=10, percentile=90):
    """
    Estimate eps automatically from data density using k-distance method.
    参数：
        X_scaled: 已标准化的输入数据 (N×2)
        k: 邻居数量（默认10）
        percentile: 选取第多少百分位的距离作为 eps（默认 90）
    返回：
        eps_est: 自动估计的 eps 值
    """
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X_scaled)
    distances, _ = nn.kneighbors(X_scaled)
    distances = np.sort(distances[:, k-1])
    eps_est = np.percentile(distances, percentile)
    return eps_est



def clean_outliers_auto_eps(
    time,
    flux,
    flux_err,
    mad_thresh=4,
    k=10,
    percentile=90,
    min_samples=5
):
    """
    自动去除光变曲线中的离群点：
    1. 使用 MAD 方法删除极端异常点；
    2. 使用 DBSCAN（自适应 eps）检测局部密度异常点；
    3. 同步筛选 flux_err，保持数据对应关系。
    """

    # --- Step 1: MAD filter ---
    median = np.median(flux)
    mad = np.median(np.abs(flux - median))

    mask_mad = np.abs(flux - median) < mad_thresh * mad

    time = time[mask_mad]
    flux = flux[mask_mad]
    flux_err = flux_err[mask_mad]

    # --- Step 2: Standardize ---
    X = np.column_stack((time, flux))
    X_scaled = StandardScaler().fit_transform(X)

    # --- Step 3: Estimate eps automatically ---
    eps_auto = estimate_eps(
        X_scaled,
        k=k,
        percentile=percentile
    )

    print(f"Estimated eps = {eps_auto:.3f}")

    # --- Step 4: DBSCAN ---
    db = DBSCAN(
        eps=eps_auto,
        min_samples=min_samples
    ).fit(X_scaled)

    mask_db = db.labels_ != -1

    # --- Step 5: Final clean data ---
    time_clean = time[mask_db]
    flux_clean = flux[mask_db]
    flux_err_clean = flux_err[mask_db]

    n_removed = len(time) - len(time_clean)
    pct_removed = 100 * n_removed / len(time)

    print(
        f"Removed {n_removed} outliers "
        f"({pct_removed:.2f}%)"
    )

    return time_clean, flux_clean, flux_err_clean



def gaussian_filter_detrend(
    seg_time,
    seg_flux,
    base_timescale,
    min_sigma,
    max_sigma
):
    """
    Apply Gaussian smoothing to one continuous segment.
    """

    # Very short segment
    if len(seg_time) < 5:
        return seg_flux.copy()

    # Median sampling interval
    dt = np.median(np.diff(seg_time))

    # Convert physical smoothing timescale to number of points
    sigma = int(base_timescale / dt)

    # Limit sigma range
    sigma = np.clip(
        sigma,
        min_sigma,
        max_sigma
    )

    print(f"Gaussian sigma = {sigma}")

    # Gaussian smoothing
    trend = gaussian_filter1d(
        seg_flux,
        sigma=sigma,
        mode="reflect"
    )

    return trend


def segmented_gaussian_detrend(
    time,
    flux,
    base_timescale=0.3,
    factor=10,
    min_sigma=5,
    max_sigma=10000
):
    """
    Perform segmented Gaussian detrending.
    """

    # ========================================================
    # 1. Detect gaps
    # ========================================================

    time_diff = np.diff(time)

    median_step = np.median(time_diff)

    gap_threshold = factor * median_step

    gaps = np.where(
        time_diff > gap_threshold
    )[0]

    segment_indices = np.split(
        np.arange(len(time)),
        gaps + 1
    )

    # ========================================================
    # 2. Gaussian smoothing for each segment
    # ========================================================

    trend = np.zeros_like(flux)

    for idx in segment_indices:

        seg_time = time[idx]
        seg_flux = flux[idx]

        trend[idx] = gaussian_filter_detrend(
            seg_time=seg_time,
            seg_flux=seg_flux,
            base_timescale=base_timescale,
            min_sigma=min_sigma,
            max_sigma=max_sigma
        )

    # ========================================================
    # 3. Detrend
    # ========================================================

    detrended_flux = flux / trend

    print(
        f"Adaptive segmented detrending complete: "
        f"{len(gaps)} gap(s)."
    )

    return detrended_flux, trend


def fold_data_to_phase(time, Porb, BJD0):
    """将数据折叠到轨道相位"""
    phase = ((time - BJD0) / Porb) % 1
    return phase

def find_primary_eclipse_bjd0(time, flux):
    """自动检测主食 BJD0"""

    # 将数据转为 NumPy 数组（确保兼容性）
    if isinstance(time, pd.Series):
        time = time.to_numpy()
    if isinstance(flux, pd.Series):
        flux = flux.to_numpy()

    # 查找局部极小值
    order = max(1, len(flux) // 10)
    min_indices = argrelextrema(flux, np.less, order=order)[0]

    if len(min_indices) == 0:
        print("fail to detect main eclipse！")
        return time[0]

    # 返回第一个局部极小值对应的时间作为主食 BJD0
    primary_eclipse_bjd0 = time[min_indices[0]]
    print(f"detedted main eclipse BJD0: {primary_eclipse_bjd0:.5f}")

    return primary_eclipse_bjd0

# -----------------------------
# 3️⃣ 极大值检测
# -----------------------------
def find_local_maxima(phase, flux, time, order):
    """在单个周期内查找局部最大值"""
    peaks = argrelextrema(flux, np.greater, order=order)[0]

    max1_phase, max2_phase = None, None
    max1_time, max2_time = None, None
    max1_flux, max2_flux = None, None

    if len(peaks) >= 2:
        max1_phase, max2_phase = phase[peaks[0]], phase[peaks[1]]
        max1_time, max2_time = time[peaks[0]], time[peaks[1]]
        max1_flux, max2_flux = flux[peaks[0]], flux[peaks[1]]

    return max1_phase, max2_phase, max1_time, max2_time, max1_flux, max2_flux

def find_maxima(time, flux, phase, unique_cycles):
    """在每个周期内查找局部最大值 (Max.I 和 Max.II)"""
    cycle_indices = unique_cycles
    unique_cycles = np.unique(cycle_indices)

    max1_phases, max2_phases = [], []
    max1_times, max2_times = [], []
    max1_flux, max2_flux = [], []

    for cycle in unique_cycles:
        mask_cycle = cycle_indices == cycle
        phase_cycle = phase[mask_cycle]
        flux_cycle = flux[mask_cycle]
        time_cycle = time[mask_cycle]

        # 按相位排序
        sort_idx = np.argsort(phase_cycle)
        phase_cycle = phase_cycle[sort_idx]
        flux_cycle = flux_cycle[sort_idx]
        time_cycle = time_cycle[sort_idx]

        # 局部极大值
        order = max(1, len(flux_cycle) // 4)
        max1, max2, time1, time2, flux1, flux2 = find_local_maxima(
            phase_cycle, flux_cycle, time_cycle, order
        )

        if max1 is not None and max2 is not None:
            max1_phases.append(max1)
            max2_phases.append(max2)
            max1_times.append(time1)
            max2_times.append(time2)
            max1_flux.append(flux1)
            max2_flux.append(flux2)
        else:
            print(f"cycle {cycle} failed to find two local maximums！")

    # 转为 NumPy 数组
    return (
        np.array(max1_phases),
        np.array(max2_phases),
        np.array(max1_times),
        np.array(max2_times),
        np.array(max1_flux),
        np.array(max2_flux),
    )


def plot_light_curve(time, flux, flux_error,
                     time_gp, flux_gp, gp_var,
                     trend, detrended_flux,
                     max1, max2):
    """绘制原始光变曲线、GP 95% 可信区间与去趋势后的曲线"""

    # GP posterior standard deviation
    gp_std = np.sqrt(np.maximum(gp_var, 0))

    # GP 95% credible interval
    gp_lower = flux_gp - 1.96 * gp_std
    gp_upper = flux_gp + 1.96 * gp_std

    plt.figure(figsize=(12, 8))

    # -------- 第一张图：原始光变曲线 + GP --------
    plt.subplot(2, 1, 1)

    plt.errorbar(time, flux, yerr=flux_error, fmt='o',
                 label='Original Flux', color='blue', alpha=0.8,
                 markersize=3, ecolor='gray', elinewidth=0.5, capsize=0)

    plt.scatter(time_gp, flux_gp, label='GP Flux',
                color='red', alpha=0.8, s=10)

    # GP 95% credible interval
    plt.fill_between(time_gp, gp_lower, gp_upper,
                     color='red', alpha=0.2, linewidth=0,
                     label='GP 95% Credible Interval')

    plt.plot(time_gp, trend, label='Gaussian Trend',
             color='black', linewidth=2)

    plt.xlabel('Time (BJD)')
    plt.ylabel('Flux')
    plt.title('Original Light Curve with GP 95% Credible Interval')
    plt.legend()

    # -------- 第二张图：去趋势后的光变曲线 --------
    plt.subplot(2, 1, 2)

    plt.scatter(time_gp, detrended_flux, label='Detrended Flux',
                color='black', alpha=0.8, s=10)

    plt.scatter(max1[0], max1[1], label='MAX1',
                color='blue', alpha=0.8)

    plt.scatter(max2[0], max2[1], label='MAX2',
                color='red', alpha=0.8)

    plt.xlabel('Time (BJD)')
    plt.ylabel('Detrended Flux')
    plt.title('Detrended Light Curve (Gaussian)')
    plt.legend()

    plt.tight_layout()
    plt.show()

from matplotlib.ticker import AutoMinorLocator, MaxNLocator


def plot_detrended_light_curve(
    time_gp,
    detrended_flux,
    max1,
    max2,
    figsize=(7.2, 3.5),
    save_path=None,
    dpi=600
):
    """
    Science-style detrended light curve.

    Parameters
    ----------
    time_gp : array-like
        GP prediction time (BKJD).
    detrended_flux : array-like
        Detrended flux or rank-transformed detrended flux.
    max1 : tuple
        (max1_times, max1_flux)
    max2 : tuple
        (max2_times, max2_flux)
    figsize : tuple
        Figure size in inches.
    save_path : str or None
        Output filename, e.g. "figure.pdf".
    dpi : int
        Resolution for rasterized elements.
    """

    # --------------------------------------------------
    # 1. Data
    # --------------------------------------------------
    time_gp = np.asarray(time_gp)
    detrended_flux = np.asarray(detrended_flux)

    max1_time = np.asarray(max1[0])
    max1_flux = np.asarray(max1[1])

    max2_time = np.asarray(max2[0])
    max2_flux = np.asarray(max2[1])

    if len(time_gp) != len(detrended_flux):
        raise ValueError(
            "time_gp and detrended_flux must have the same length."
        )

    # --------------------------------------------------
    # 2. Publication settings
    # --------------------------------------------------
    with plt.rc_context({
        "font.family": "Arial",
        "font.size": 7,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": dpi
    }):

        # --------------------------------------------------
        # 3. Figure
        # --------------------------------------------------
        fig, ax = plt.subplots(figsize=figsize)

        # Restrained scientific colour palette
        color_flux = "#555555"
        color_max1 = "#2166AC"
        color_max2 = "#B2182B"

        # Detrended light curve
        ax.scatter(
            time_gp,
            detrended_flux,
            s=0.6,
            color=color_flux,
            alpha=0.40,
            linewidths=0,
            rasterized=True,
            label="Detrended flux",
            zorder=1
        )

        # MAX1
        ax.scatter(
            max1_time,
            max1_flux,
            s=7,
            color=color_max1,
            alpha=0.95,
            linewidths=0,
            label="MAX1",
            zorder=3
        )

        # MAX2
        ax.scatter(
            max2_time,
            max2_flux,
            s=7,
            color=color_max2,
            alpha=0.95,
            linewidths=0,
            label="MAX2",
            zorder=3
        )

        # --------------------------------------------------
        # 4. Axis labels
        # --------------------------------------------------
        ax.set_xlabel("Time (BKJD)")

        # If detrended_flux has been rank-transformed,
        # change this to "Rank-normalized flux".
        ax.set_ylabel("Detrended flux")

        # --------------------------------------------------
        # 5. Axis styling
        # --------------------------------------------------
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.xaxis.set_major_locator(
            MaxNLocator(nbins=5)
        )
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=5)
        )

        ax.xaxis.set_minor_locator(
            AutoMinorLocator(2)
        )
        ax.yaxis.set_minor_locator(
            AutoMinorLocator(2)
        )

        ax.tick_params(
            axis="both",
            which="both",
            direction="in",
            top=False,
            right=False
        )

        ax.grid(False)

        # --------------------------------------------------
        # 6. Legend
        # --------------------------------------------------
        ax.legend(
            loc="best",
            frameon=False,
            markerscale=1.5,
            handletextpad=0.35,
            labelspacing=0.3,
            borderaxespad=0.3
        )

        # --------------------------------------------------
        # 7. Layout
        # --------------------------------------------------
        fig.subplots_adjust(
            left=0.19,
            right=0.97,
            bottom=0.21,
            top=0.96
        )



        plt.show()
        plt.close(fig)



def plot_phase_folded_maxima(phase, flux, max1_phases, max2_phases, max1_flux, max2_flux):
    """绘制相位折叠图，包括最大值点"""
    plt.figure(figsize=(12, 6))

    # 绘制去趋势后的光变曲线
    plt.scatter(phase, flux, color='royalblue', alpha=0.3, label='Detrended Flux')

    # 绘制局部最大值点
    plt.scatter(max1_phases, max1_flux, color='red', label='MAX1', alpha=0.8, s=50)
    plt.scatter(max2_phases, max2_flux, color='green', label='MAX2', alpha=0.8, s=50)

    plt.xlabel('Orbital Phase')
    plt.ylabel('Detrended Flux')
    plt.title('Phase Folded Light Curve with Maxima')
    plt.legend()
    plt.grid(True)
    plt.show()



def min_max_normalize(data):
    """
    将时间序列数据归一化到 [0, 1] 范围内。

    参数：
        data (list, np.ndarray, or pd.Series): 输入的一维时间序列数据。

    返回：
        normalized_data (np.ndarray): 归一化后的数据，范围在 [0, 1]。
    """

    data = np.array(data)
    min_val = np.min(data)
    max_val = np.max(data)

    if max_val == min_val:
        # 所有值都相同，归一化无意义，返回全 0 或报错均可
        return np.zeros_like(data)

    normalized_data = (data - min_val) / (max_val - min_val)
    return normalized_data


def predict_in_chunks(gp, y_train, t_grid, chunk_mem_bytes, dtype=np.float64):
    """
    Predict in chunks to avoid allocating (n_train x n_pred) big matrix.
    Returns mu (1d), var (1d).
    chunk_mem_bytes: 控制单块内存预算（字节），自动计算 chunk size。
    """
    n_train = len(y_train)
    n_pred = len(t_grid)
    itemsize = np.dtype(dtype).itemsize
    # 避免 chunk_size 过小或过大；chunk_size ~ chunk_mem_bytes / (n_train * itemsize)
    chunk_size = max(1000, int(chunk_mem_bytes / (max(1, n_train) * itemsize)))
    chunk_size = min(n_pred, chunk_size)

    mus = []
    vars_ = []

    start = 0
    while start < n_pred:
        end = min(start + chunk_size, n_pred)
        t_chunk = t_grid[start:end]
        try:
            mu_chunk, var_chunk = gp.predict(y_train, t_chunk, return_var=True)
        except MemoryError:
            # 如果 chunk 仍然 OOM，缩小 chunk，再试一次
            chunk_size = max(200, chunk_size // 2)
            print(f"MemoryError in predict: reducing chunk_size to {chunk_size} and retrying")
            continue
        mus.append(np.asarray(mu_chunk))
        vars_.append(np.asarray(var_chunk))
        start = end

    mu = np.concatenate(mus)
    var = np.concatenate(vars_)
    return mu, var



def run_gp(ori_time, ori_flux, flux_err, chunk_mem_bytes):

    flux_mean = np.mean(ori_flux)
    flux_std = np.std(ori_flux)

    # GP kernel
    kernel = (
        terms.Matern32Term(sigma=flux_std, rho=0.07)
        + terms.RealTerm(a=(0.05 * flux_std)**2, c=1e-6)
    )

    # # Additional white noise (jitter)
    # jitter = 0.05 * flux_std
    #
    # # Combine measurement errors and jitter
    # effective_err = np.sqrt(flux_err**2 + jitter**2)

    # Gaussian Process
    gp = GaussianProcess(kernel, mean=flux_mean)
    gp.compute(ori_time, yerr=flux_err)

    # Prediction grid
    t_grid = np.linspace(
        ori_time.min(),
        ori_time.max(),
        10 * len(ori_time)
    )

    # GP prediction
    mu, var = predict_in_chunks(
        gp,
        ori_flux,
        t_grid,
        chunk_mem_bytes=chunk_mem_bytes
    )

    return t_grid, mu, var




# ---------- 处理单文件的函数（被并行调用） ----------
def process_file(file_path, porb, chunk_mem_bytes):

    pid = os.getpid()
    t0 = time.time()

    try:
        print(f"[PID {pid}] Processing {file_path} ...")

        # ====================================================
        # 1. Preprocess
        # ====================================================

        ori_time, ori_flux, flux_err= preprocess_fits(
            file_path
        )

        # ====================================================
        # 2. Gaussian Process
        # ====================================================

        t_grid, mu, var = run_gp(
            ori_time,
            ori_flux,
            flux_err,
            chunk_mem_bytes
        )

        # ====================================================
        # 3. Remove gaps
        # ====================================================

        gpr_time_clean, gpr_flux_clean, gpr_var_clean = remove_gaps_from_gp(
            ori_time,
            t_grid,
            mu,
            var,
            gap_factor=10.0
        )

        # ====================================================
        # 4. Detrending
        # ====================================================

        BJD0C = find_primary_eclipse_bjd0(
            ori_time,
            ori_flux
        )

        cycle_indices = np.floor(
            (gpr_time_clean - BJD0C) / porb
        ).astype(int)

        detrended_flux, trend = segmented_gaussian_detrend(
            gpr_time_clean,
            gpr_flux_clean,
            base_timescale=porb
        )

        # detrended_flux = (
        #     sp.rankdata(detrended_flux)
        #     / len(detrended_flux)
        # )

        # ====================================================
        # 5. Phase folding
        # ====================================================

        phase = fold_data_to_phase(
            gpr_time_clean,
            porb,
            BJD0C
        )

        # ====================================================
        # 6. Find maxima
        # ====================================================

        (
            max1,
            max2,
            max1_times,
            max2_times,
            max1_flux,
            max2_flux
        ) = find_maxima(
            gpr_time_clean,
            detrended_flux,
            phase,
            cycle_indices
        )

        combined_time_sector = np.concatenate([
            max1_times,
            max2_times
        ])

        combined_flux_sector = np.concatenate([
            max1_flux,
            max2_flux
        ])

        combined_flux_sector = min_max_normalize(
            combined_flux_sector
        )

        # ====================================================
        # Finished
        # ====================================================

        elapsed = time.time() - t0

        print(
            f"[PID {pid}] Done {file_path} "
            f"in {elapsed:.1f}s "
            f"(n_train={len(ori_time)}, "
            f"n_pred={len(t_grid)})"
        )

        return {
            "success": True,
            "file": file_path,
            "ori_time": ori_time,
            "ori_flux": ori_flux,
            "flux_error": flux_err,
            "max1_times": np.asarray(max1_times),
            "max2_times": np.asarray(max2_times),

            "max1_flux": np.asarray(max1_flux),
            "max2_flux": np.asarray(max2_flux),

            "all_max_time_sectors_normalization":
                np.asarray(combined_time_sector),

            "all_max_flux_sectors_normalization":
                np.asarray(combined_flux_sector),

            "gpr_time_clean": gpr_time_clean,
            "gpr_flux_clean": gpr_flux_clean,

            "trend": trend,
            "detrended_flux": detrended_flux,

            "var": gpr_var_clean,

        }

    except Exception as e:

        elapsed = time.time() - t0

        print(
            f"[PID {pid}] ERROR processing "
            f"{file_path}: {repr(e)} "
            f"(elapsed {elapsed:.1f}s)"
        )

        return {
            "success": False,
            "file": file_path,
            "error": repr(e)
        }


def concat_results(results, key):
    arrays = [r[key] for r in results if len(r[key]) > 0]

    if not arrays:
        return np.array([])

    return np.concatenate(arrays)

