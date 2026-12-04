import os
import requests
import tarfile
from bs4 import BeautifulSoup


# ============================================================
# Settings
# ============================================================

# Kepler Eclipsing Binary Archive
url = "https://archive.stsci.edu/pub/kepler/lightcurves/tarfiles/EclipsingBinaries/"

# Directory used to store downloaded and extracted files
download_dir = r"C:\Users\WORKPLACE_PYTHON\YEAR2_CLEAN\output\Keplar_data\tgz"

os.makedirs(download_dir, exist_ok=True)


# ============================================================
# 1. Find all .tgz files
# ============================================================

print("Searching for .tgz files...")

response = requests.get(url)
response.raise_for_status()

soup = BeautifulSoup(response.text, "html.parser")

tgz_links = [
    url + node.get("href")
    for node in soup.find_all("a")
    if node.get("href") and node.get("href").endswith(".tgz")
]

print(f"Found {len(tgz_links)} .tgz files.")


# ============================================================
# 2. Download and extract
# ============================================================

for link in tgz_links:

    tgz_file_name = link.split("/")[-1]

    # Folder for this archive
    extract_folder = os.path.join(
        download_dir,
        tgz_file_name.replace(".tgz", "")
    )

    os.makedirs(extract_folder, exist_ok=True)

    # Location of the .tgz file
    tgz_file_path = os.path.join(
        extract_folder,
        tgz_file_name
    )

    # --------------------------------------------------------
    # Download
    # --------------------------------------------------------

    if not os.path.exists(tgz_file_path):

        print(f"Downloading {tgz_file_name}...")

        with requests.get(link, stream=True) as r:
            r.raise_for_status()

            with open(tgz_file_path, "wb") as f:

                for chunk in r.iter_content(chunk_size=8192):

                    if chunk:
                        f.write(chunk)

        print(f"Downloaded: {tgz_file_name}")

    else:

        print(f"Already downloaded: {tgz_file_name}")

    # --------------------------------------------------------
    # Extract
    # --------------------------------------------------------

    print(f"Extracting {tgz_file_name}...")

    with tarfile.open(tgz_file_path, "r:gz") as tar:
        tar.extractall(path=extract_folder)

    print(f"Extracted to: {extract_folder}")


print("\nAll downloads and extractions completed.")