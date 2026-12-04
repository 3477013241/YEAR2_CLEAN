import requests
from bs4 import BeautifulSoup
import pandas as pd
from io import StringIO
import sqlite3
import os

# Define the base URL and the range of pages
base_url = 'https://keplerebs.villanova.edu/'
num_pages = 59

# Create an empty list for DataFrames
dataframes = []

# Loop through each page
for page in range(1, num_pages + 1):
    url = f'{base_url}?page={page}'
    response = requests.get(url)

    # Check if the request was successful
    if response.status_code == 200:
        soup = BeautifulSoup(response.text, 'html.parser')
        tables = soup.find_all('table')

        if not tables:
            print(f"No tables found on page {page}.")
            continue

        for i, table in enumerate(tables):
            try:
                df = pd.read_html(StringIO(str(table)))[0]
                dataframes.append(df)
            except ValueError as e:
                print(f"Failed to parse table {i + 1} on page {page}: {e}")
    else:
        print(f"Request failed, status code: {response.status_code}, page: {page}")

# Concatenate all DataFrames
if dataframes:
    combined_df = pd.concat(dataframes, ignore_index=True)

    # Save data to an SQLite database
    output_dir = r"C:\Users\WORKPLACE_PYTHON\YEAR2_CLEAN\output"
    os.makedirs(output_dir, exist_ok=True)

    db_path = os.path.join(output_dir, "kepler_ebs_data_V3.db")
    conn = sqlite3.connect(db_path)

    table_name = 'kepler_ebs'

    combined_df.to_sql(table_name, conn, if_exists='replace', index=False)

    print(f"Data has been saved to the SQLite database {db_path}, with table name '{table_name}'.")

    # Check for duplicate KIC IDs
    cursor = conn.cursor()
    cursor.execute(
        f'SELECT "KIC/EPIC", COUNT(*) FROM "{table_name}" '
        f'GROUP BY "KIC/EPIC" HAVING COUNT(*) > 1'
    )
    duplicates = cursor.fetchall()

    if duplicates:
        print("Duplicate KIC IDs found:")
        for dup in duplicates:
            print(f"KIC ID: {dup[0]} appears {dup[1]} times")
    else:
        print("No duplicate KIC IDs found.")

    # Read the first 10 rows from the database
    top_ten_df = pd.read_sql(
        f"SELECT * FROM {table_name} LIMIT 10", conn
    )
    conn.close()

    # Display the first 10 rows of data
    print("The first 10 rows of data from the database:")
    print(top_ten_df)

else:
    print("No data to save.")