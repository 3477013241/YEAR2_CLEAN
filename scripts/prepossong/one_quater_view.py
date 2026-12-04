
import os
import numpy as np

from prepossing.function import *


# ============================================================
# Parameters
# ============================================================

# 手动指定 FITS 文件
fits_file = (
    r"C:\Users\r01hz24@abdn.ac.uk\PycharmProjects\pythonProject\test\KEB\plot_time_series\plot_by_kic\009414905\kplr009414905-2010265121752_llc.fits"
)

Porb = 0.4565263

DEFAULT_CHUNK_MEM = 200e6

output_dir = r"C:\Users\WORKPLACE_PYTHON\YEAR2\file\output\OC"


# ============================================================
# Main
# ============================================================

def main():

    if not os.path.isfile(fits_file):
        raise FileNotFoundError(f"FITS file not found: {fits_file}")

    print(f"Processing: {fits_file}")

    # Process one FITS file
    result = process_file(
        fits_file,
        Porb,
        DEFAULT_CHUNK_MEM
    )

    if result is None:
        print("No result returned.")
        return

    if not result.get("success", False):
        print("Processing failed:", result.get("error"))
        return

    # Original light curve
    ori_time = np.asarray(result["ori_time"])
    ori_flux = np.asarray(result["ori_flux"])
    flux_error = np.asarray(result["flux_error"])

    # GP results
    gpr_time_clean = np.asarray(result["gpr_time_clean"])
    gpr_flux_clean = np.asarray(result["gpr_flux_clean"])
    gpr_var_clean = np.asarray(result["var"])

    # Detrending
    trend = np.asarray(result["trend"])
    detrended_flux = np.asarray(result["detrended_flux"])

    # Maxima
    max1_time = np.asarray(result["max1_times"])
    max1_flux = np.asarray(result["max1_flux"])

    max2_time = np.asarray(result["max2_times"])
    max2_flux = np.asarray(result["max2_flux"])

    # Check GP array lengths
    lengths = [
        len(gpr_time_clean),
        len(gpr_flux_clean),
        len(gpr_var_clean),
        len(trend),
        len(detrended_flux)
    ]

    if len(set(lengths)) != 1:
        raise ValueError(f"GP array lengths do not match: {lengths}")

    # Output path
    os.makedirs(output_dir, exist_ok=True)

    fits_name = os.path.splitext(os.path.basename(fits_file))[0]

    save_path = os.path.join(
        output_dir,
        f"GP_{fits_name}.pdf"
    )



    plot_detrended_light_curve(
        gpr_time_clean,
        detrended_flux,
        (max1_time, max1_flux),
        (max2_time, max2_flux),
        figsize=(3.5, 2.4)

    )


    print(f"Figure saved to: {save_path}")


if __name__ == "__main__":
    main()
