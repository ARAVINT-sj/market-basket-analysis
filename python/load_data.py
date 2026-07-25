#!/usr/bin/env python3
"""
load_data.py - Load CSV files into SQLite database
This script reads CSV files from data/raw/ and creates SQLite database
"""

import pandas as pd
import sqlite3
from pathlib import Path

print("=" * 70)
print("DATA LOADING - BRAZILIAN E-COMMERCE DATASET")
print("=" * 70)

# Define paths
PROJECT_ROOT = Path(__file__).parent.parent  # Go up to market-basket-analysis/
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DB_PATH = PROJECT_ROOT / "data" / "database" / "ecommerce.db"

# Ensure database directory exists
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

print(f"\n📁 Project Root: {PROJECT_ROOT}")
print(f"📁 Raw Data Directory: {RAW_DATA_DIR}")
print(f"📁 Database Path: {DB_PATH}")

# Map CSV files to table names (using actual Kaggle filenames)
csv_files = {
    'customers': RAW_DATA_DIR / 'olist_customers_dataset.csv',
    'products': RAW_DATA_DIR / 'olist_products_dataset.csv',
    'orders': RAW_DATA_DIR / 'olist_orders_dataset.csv',
    'order_items': RAW_DATA_DIR / 'olist_order_items_dataset.csv'
}

print("\n" + "-" * 70)
print("CHECKING FOR CSV FILES:")
print("-" * 70)

all_files_exist = True
for table_name, file_path in csv_files.items():
    if file_path.exists():
        file_size = file_path.stat().st_size / (1024 * 1024)  # Convert to MB
        print(f"✓ {file_path.name} found ({file_size:.2f} MB)")
    else:
        print(f"✗ {file_path.name} NOT FOUND")
        print(f"  Expected at: {file_path}")
        all_files_exist = False

if not all_files_exist:
    print("\n⚠️  ERROR: Not all CSV files found!")
    print("Make sure these 4 files are in: data/raw/")
    print("  - olist_customers_dataset.csv")
    print("  - olist_products_dataset.csv")
    print("  - olist_orders_dataset.csv")
    print("  - olist_order_items_dataset.csv")
    exit(1)

# Connect to database
print("\n" + "-" * 70)
print("LOADING DATA INTO DATABASE:")
print("-" * 70)

try:
    connection = sqlite3.connect(str(DB_PATH))
    print(f"\n✓ Connected to database: {DB_PATH}")
    
    # Load each CSV file
    for table_name, file_path in csv_files.items():
        print(f"\n  Loading {file_path.name}...")
        
        # Read CSV
        df = pd.read_csv(file_path)
        
        # Show info
        print(f"    Rows: {len(df):,}")
        print(f"    Columns: {len(df.columns)}")
        
        # Load into SQLite
        df.to_sql(table_name, connection, if_exists='replace', index=False)
        print(f"    ✓ Loaded into table '{table_name}'")
    
    connection.close()
    print(f"\n✓ All data loaded successfully!")
    
except Exception as e:
    print(f"\n✗ ERROR: {e}")
    exit(1)

# Verify data
print("\n" + "-" * 70)
print("VERIFYING DATA:")
print("-" * 70)

try:
    connection = sqlite3.connect(str(DB_PATH))
    
    for table_name in csv_files.keys():
        query = f"SELECT COUNT(*) as row_count FROM {table_name}"
        result = pd.read_sql_query(query, connection)
        row_count = result['row_count'][0]
        print(f"✓ {table_name}: {row_count:,} rows")
    
    # Show sample data from each table
    print("\n" + "-" * 70)
    print("SAMPLE DATA (first 2 rows from each table):")
    print("-" * 70)
    
    for table_name in csv_files.keys():
        print(f"\n{table_name.upper()}:")
        df = pd.read_sql_query(f"SELECT * FROM {table_name} LIMIT 2", connection)
        print(df.to_string())
        print()
    
    connection.close()
    
except Exception as e:
    print(f"\n✗ ERROR during verification: {e}")
    exit(1)

print("=" * 70)
print("✓ STEP 2 COMPLETE - Data Successfully Loaded!")
print("=" * 70)
print("\nDatabase created: data/database/ecommerce.db")
print("Tables created: customers, products, orders, order_items")
print("\n📊 Ready for Step 3: SQL Exploration")