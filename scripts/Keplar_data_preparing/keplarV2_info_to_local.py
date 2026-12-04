import requests
from bs4 import BeautifulSoup
import sqlite3


def create_database():
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS {table_name} (
        kic REAL PRIMARY KEY,        -- KIC
        type TEXT,                   -- TYPE
        bjd0 REAL,                   -- BJD0
        p0 REAL,                     -- P0
        kmag REAL,                   -- Kmag
        t2_t1 REAL,                  -- T2/T1
        rho1_rho2 REAL,              -- ρ1+ρ2
        q REAL,                      -- q
        e_sin_omega REAL,            -- e sin ω
        e_cos_omega REAL,            -- e cos ω
        ff REAL,                     -- FF
        sin_i REAL                   -- sin i
    )
    """)
    conn.commit()
    conn.close()


def save_to_database(data):
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()

    for record in data:
        try:
            # Ensure all values are properly handled
            kic = float(record[0]) if record[0] else None
            type_ = str(record[1]) if record[1] else None
            bjd0 = float(record[2]) if record[2] else None
            p0 = float(record[3]) if record[3] else None
            kmag = float(record[4]) if record[4] else None
            t2_t1 = float(record[5]) if record[5] else None
            rho1_rho2 = float(record[6]) if record[6] else None
            q = float(record[7]) if record[7] else None
            e_sin_omega = float(record[8]) if record[8] else None
            e_cos_omega = float(record[9]) if record[9] else None
            ff = float(record[10]) if record[10] else None
            sin_i = float(record[11]) if record[11] else None

            # Insert the record
            cursor.execute(f"""
            INSERT OR REPLACE INTO {table_name} (kic, type, bjd0, p0, kmag, t2_t1, rho1_rho2, q, 
                e_sin_omega, e_cos_omega, ff, sin_i)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (kic, type_, bjd0, p0, kmag, t2_t1, rho1_rho2, q,
            e_sin_omega, e_cos_omega, ff, sin_i))
        except Exception as e:
            print(f"Error inserting record {record}: {e}")

    conn.commit()
    conn.close()


def scrape_data():
    url = "https://keplerebs.villanova.edu/v2"
    response = requests.get(url)
    if response.status_code != 200:
        print(f"Failed to access {url}. Status code: {response.status_code}")
        return []

    soup = BeautifulSoup(response.content, 'html.parser')
    table = soup.find("table")
    if not table:
        print("Table not found on the page.")
        return []

    rows = table.find_all("tr")

    # 自动判断第一行是否为表头
    first_row = rows[0]
    is_header = bool(first_row.find_all("th"))
    if is_header:
        rows = rows[1:]  # 跳过表头

    data = []
    for row in rows:
        cols = row.find_all("td")

        # 确保列数符合要求
        if len(cols) < 12:
            print(f"Row skipped due to insufficient columns: {len(cols)}")
            continue

        def safe_float(value):
            """Convert to float or return None if conversion fails."""
            try:
                return float(value)
            except ValueError:
                return None

        # 解析每一列
        record = [
            safe_float(cols[0].text.strip()),  # KIC
            cols[1].text.strip(),  # TYPE
            safe_float(cols[2].text.strip()),  # BJD0
            safe_float(cols[3].text.strip()),  # P0
            safe_float(cols[4].text.strip()),  # Kmag
            safe_float(cols[5].text.strip()),  # T2/T1
            safe_float(cols[6].text.strip()),  # ρ1+ρ2
            safe_float(cols[7].text.strip()),  # q
            safe_float(cols[8].text.strip()),  # e sin ω
            safe_float(cols[9].text.strip()),  # e cos ω
            safe_float(cols[10].text.strip()),  # FF
            safe_float(cols[11].text.strip())  # sin i
        ]
        data.append(record)

    return data


# Main process
if __name__ == "__main__":

    import os

    output_dir = r"C:\Users\WORKPLACE_PYTHON\YEAR2_CLEAN\output"

    os.makedirs(output_dir, exist_ok=True)

    db_name = os.path.join(
        output_dir,
        "kepler_ebs_data_V2.db"
    )
    table_name = "kepler_ebs"

    create_database()
    scraped_data = scrape_data()

    # 打印调试信息
    print(f"Number of rows scraped: {len(scraped_data)}")
    if scraped_data:
        print("First row of scraped data:", scraped_data[0])

    # 保存数据到数据库
    if scraped_data:
        save_to_database(scraped_data)
        print(f"Data saved successfully to {db_name}.")
    else:
        print("No data was scraped.")
