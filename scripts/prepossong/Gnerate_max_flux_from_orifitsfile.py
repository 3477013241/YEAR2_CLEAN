
from concurrent.futures import ProcessPoolExecutor, as_completed
from prepossing.function import *
import os



# ---------- 参数 ----------
fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\plot_time_series\plot_by_kic\009414905"
Porb = 0.4565263

# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\plot_time_series\plot_by_kic\003956545"
# Porb = 0.3302801  # Orbital period


# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\plot_time_series\plot_by_kic\004071600"
# Porb = 1.6746345

# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\plot_time_series\plot_by_kic\005471619"
# Porb = 0.9628354

# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\plot_time_series\plot_by_kic\006370665"
# Porb = 0.9323156

# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\plot_time_series\plot_by_kic\007830460"
# Porb = 3.3977502

# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\type_plot\OC\007_002715417_p0_0_23645"
# Porb = 0.2364399

# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\type_plot\OC\010_007871200_p0_0_24291"
# Porb = 0.2429038
#
# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\type_plot\D\002309587_p0_1_83850"
# Porb = 1.8385106

# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\type_plot\D\012506351_p0_2_45535"
# Porb = 2.4555173

# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\type_plot\D\002445134_p0_8_41203"
# Porb = 8.41203

# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\type_plot\OC\034_011566174_p0_0_27687"
# Porb = 0.2768752

# fits_folder = r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\type_plot\D\002445134_p0_8_41203"
# Porb = 8.41203

output_dir = r"C:\Users\WORKPLACE_PYTHON\YEAR2\file\output\OC"

DEFAULT_N_GRID = 40000        # 原来使用 40000，太大可能导致 OOM
DEFAULT_CHUNK_MEM = 200e6     # 每次 chunk 目标内存（字节），默认 200 MB
MAX_WORKERS = 4               # 并行进程数（按你的 i5-1345U 推荐 2-4）



def main():
    fits_files = [os.path.join(fits_folder, f) for f in os.listdir(fits_folder) if f.endswith(".fits")]
    print(f"Found {len(fits_files)} fits files. Running with up to {MAX_WORKERS} workers.")

    results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_file, f, Porb, DEFAULT_CHUNK_MEM): f for f in fits_files}
        for fut in as_completed(futures):
            fp = futures[fut]
            try:
                res = fut.result()
            except Exception as e:
                print(f"Fatal error for {fp}: {repr(e)}")
                continue
            if res is None:
                print(f"No result for {fp}")
                continue
            if not res.get("success", False):
                print(f"Failed: {res.get('file')} -> {res.get('error')}")
                continue
            results.append(res)
            print(f"Collected result for {res['file']}")


    if len(results) == 0:
        print("No successful results to concatenate. Exiting.")
        return
    all_max1_time = concat_results(results, "max1_times")
    all_max2_time = concat_results(results, "max2_times")

    all_max1_flux = concat_results(results, "max1_flux")
    all_max2_flux = concat_results(results, "max2_flux")

    all_gpr_time_clean = concat_results(results, "gpr_time_clean")
    all_gpr_flux_clean = concat_results(results, "gpr_flux_clean")
    all_gpr_flux_var = concat_results(results, "var")

    all_detrended_flux = concat_results(results, "detrended_flux")
    all_trend = concat_results(results, "trend")

    all_ori_time = concat_results(results, "ori_time")
    all_ori_flux = concat_results(results, "ori_flux")
    all_ori_flux_error = concat_results(results, "flux_error")

    plot_light_curve(all_ori_time,all_ori_flux,all_ori_flux_error,
                     all_gpr_time_clean,all_gpr_flux_clean,all_gpr_flux_var,
                     all_trend,all_detrended_flux,
                     (all_max1_time, all_max1_flux),
                     (all_max2_time, all_max2_flux))


    # --- Combine both maxima into one series ---
    combined_time = np.concatenate([all_max1_time, all_max2_time])
    combined_flux = np.concatenate([all_max1_flux, all_max2_flux])

    # --- Sort by time ---
    sorted_indices = np.argsort(combined_time)
    combined_time_sorted = combined_time[sorted_indices]
    combined_flux_sorted = combined_flux[sorted_indices]

    # --- Plot combined time series ---
    plt.figure(figsize=(10, 5))
    plt.scatter(all_max1_time, all_max1_flux, color='tab:blue', label='Max I', s=20, alpha=0.7)
    plt.scatter(all_max2_time, all_max2_flux, color='tab:orange', label='Max II', s=20, alpha=0.7)

    plt.plot(combined_time_sorted, combined_flux_sorted, color='gray', lw=1, alpha=0.6, label='Combined trend')

    plt.xlabel("Time (BJD - 2454833)")
    plt.ylabel("Flux (normalized)")
    plt.title("Combined Maxima Time Series (Max I & Max II)")
    plt.legend()
    plt.grid(True, ls="--", alpha=0.4)
    plt.tight_layout()

    # 提取 KIC ID（文件夹名）
    kic_id = os.path.basename(os.path.normpath(fits_folder))

    os.makedirs(output_dir, exist_ok=True)

    # 生成保存路径
    save_path = os.path.join(output_dir, f"maxima_combined_{kic_id}.npz")

    print(save_path)


    np.savez(
        save_path,
        all_max1_time=all_max1_time,
        all_max1_flux=all_max1_flux,
        all_max2_time=all_max2_time,
        all_max2_flux=all_max2_flux,
        combined_time_sorted=combined_time_sorted,
        combined_flux_sorted=combined_flux_sorted,

    )
    print(f"Saved all maxima arrays to {save_path}")



if __name__ == "__main__":
    main()

