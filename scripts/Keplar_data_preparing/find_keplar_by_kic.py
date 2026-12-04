import os
import re
import shutil  # Import shutil for file copying
import requests
import tarfile
from bs4 import BeautifulSoup
from astropy.io import fits
import matplotlib.pyplot as plt

# 指定您想查找的特定 KIC 号
target_kic = '009414905'  # 请将此处的值改为您要查找的 KIC

# 基础 URL 和文件夹路径
input_folder = r'C:\Users\WORKPLACE_PYTHON\YEAR2_CLEAN\output\Keplar_data\tgz'
output_base_dir = r'C:\Users\WORKPLACE_PYTHON\YEAR2_CLEAN\output\Keplar_data\keplar_data_by_kic'

output_base_dir = os.path.join(output_base_dir, target_kic)

# 创建输出文件夹（如果不存在）
os.makedirs(output_base_dir, exist_ok=True)

# 在解压的文件中查找包含指定 KIC 号的 FITS 文件
target_files = []

for root, _, files in os.walk(input_folder):
    for file in files:
        if file.endswith('.fits'):
            # 使用正则表达式匹配文件名中的 KIC 号
            match = re.search(r'kplr(\d+)', file)
            if match and match.group(1) == target_kic:
                file_path = os.path.join(root, file)
                target_files.append(file_path)

                # 复制文件到输出目录
                shutil.copy(file_path, output_base_dir)
                print(f"已复制文件 {file} 到 {output_base_dir}")

# 打印找到的文件路径
if target_files:
    print(f"找到包含 KIC {target_kic} 的 FITS 文件：")
    for file in target_files:
        print(f" - {file}")
else:
    print(f"未找到包含 KIC {target_kic} 的 FITS 文件。")

# 绘制时间序列
for file_path in target_files:
    with fits.open(file_path) as hdul:
        data = hdul[1].data
        time = data['TIME']
        flux = data['PDCSAP_FLUX']
        flux_err = data['PDCSAP_FLUX_ERR']  # 假设 PDCSAP_FLUX_ERR 包含 flux 误差值

    # 绘制时间序列图
    plt.figure()
    plt.errorbar(time, flux, yerr=flux_err, fmt='.', markersize=1, ecolor='gray', elinewidth=0.5, capsize=1)
    plt.xlabel('Time (BJD - 2454833)')
    plt.ylabel('Flux (e-/s)')
    plt.title(f"Time Series - {os.path.basename(file_path)}")

    # 保存绘图到输出文件夹
    output_file = os.path.join(output_base_dir, f"{os.path.basename(file_path).replace('.fits', '.png')}")
    plt.savefig(output_file)
    plt.close()  # 关闭图形以释放内存
    print(f"已保存 {output_file}")

print(f"包含 KIC {target_kic} 的时间序列图和 FITS 文件已保存至 {output_base_dir}")
