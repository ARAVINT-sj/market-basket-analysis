#!/usr/bin/env python3
"""
explore_data.py - Explore and analyze the data using SQL queries
This script runs exploration queries and displays results
"""

import pandas as pd
import sqlite3
from pathlib import Path

print("=" * 80)
print("STEP 3: DATA EXPLORATION & VALIDATION")
print("=" * 80)

# Define database path
PROJECT_ROOT = Path(__file__).parent.parent
DB_PATH = PROJECT_ROOT / "data" / "database" / "ecommerce.db"

print(f"\n📁 Database: {DB_PATH}")

# Connect to database
try:
    connection = sqlite3.connect(str(DB_PATH))
    print("✓ Connected to database\n")
except Exception as e:
    print(f"✗ Error connecting to database: {e}")
    exit(1)

# Define all exploration queries
queries = {
    "1. Table Row Counts": """
        SELECT 
            'customers' as table_name, COUNT(*) as row_count
        FROM customers
        UNION ALL
        SELECT 'products', COUNT(*) FROM products
        UNION ALL
        SELECT 'orders', COUNT(*) FROM orders
        UNION ALL
        SELECT 'order_items', COUNT(*) FROM order_items
    """,
    
    "2. Customers Overview": """
        SELECT 
            COUNT(DISTINCT customer_id) as unique_customers,
            COUNT(DISTINCT customer_unique_id) as unique_persons,
            COUNT(DISTINCT customer_state) as states,
            COUNT(DISTINCT customer_city) as cities
        FROM customers
    """,
    
    "3. Products Overview": """
        SELECT 
            COUNT(DISTINCT product_id) as unique_products,
            COUNT(DISTINCT product_category_name) as categories,
            ROUND(MIN(product_weight_g), 2) as min_weight_g,
            ROUND(MAX(product_weight_g), 2) as max_weight_g
        FROM products
    """,
    
    "4. Orders Timeline": """
        SELECT 
            MIN(order_purchase_timestamp) as earliest_order,
            MAX(order_purchase_timestamp) as latest_order,
            COUNT(DISTINCT DATE(order_purchase_timestamp)) as total_days
        FROM orders
    """,
    
    "5. Order Status Distribution": """
        SELECT 
            order_status,
            COUNT(*) as count,
            ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM orders), 2) as percentage
        FROM orders
        GROUP BY order_status
        ORDER BY count DESC
    """,
    
    "6. Items per Order": """
        SELECT 
            ROUND(AVG(items_per_order), 2) as avg_items,
            MIN(items_per_order) as min_items,
            MAX(items_per_order) as max_items
        FROM (
            SELECT COUNT(*) as items_per_order
            FROM order_items
            GROUP BY order_id
        )
    """,
    
    "7. Price Statistics": """
        SELECT 
            ROUND(MIN(price), 2) as min_price,
            ROUND(AVG(price), 2) as avg_price,
            ROUND(MAX(price), 2) as max_price
        FROM order_items
    """,
    
    "8. Top 10 Product Categories": """
        SELECT 
            p.product_category_name as category,
            COUNT(oi.order_item_id) as purchases,
            COUNT(DISTINCT oi.order_id) as unique_orders,
            ROUND(AVG(oi.price), 2) as avg_price
        FROM order_items oi
        JOIN products p ON oi.product_id = p.product_id
        GROUP BY p.product_category_name
        ORDER BY purchases DESC
        LIMIT 10
    """,
    
    "9. Customer Purchase Frequency": """
        SELECT 
            purchase_frequency,
            COUNT(DISTINCT customer_id) as customers,
            ROUND(COUNT(DISTINCT customer_id) * 100.0 / 
                (SELECT COUNT(DISTINCT customer_id) FROM orders), 2) as percentage
        FROM (
            SELECT customer_id, COUNT(DISTINCT order_id) as purchase_frequency
            FROM orders
            GROUP BY customer_id
        )
        GROUP BY purchase_frequency
        ORDER BY purchase_frequency
        LIMIT 10
    """,
    
    "10. Top 10 States by Revenue": """
        SELECT 
            c.customer_state as state,
            COUNT(DISTINCT c.customer_id) as customers,
            COUNT(DISTINCT o.order_id) as orders,
            ROUND(SUM(oi.price), 2) as total_revenue
        FROM customers c
        JOIN orders o ON c.customer_id = o.customer_id
        JOIN order_items oi ON o.order_id = oi.order_id
        GROUP BY c.customer_state
        ORDER BY total_revenue DESC
        LIMIT 10
    """,
}

# Execute queries
print("-" * 80)
print("QUERY RESULTS:")
print("-" * 80)

try:
    for query_name, query in queries.items():
        print(f"\n{query_name}")
        print("-" * 80)
        
        df = pd.read_sql_query(query, connection)
        print(df.to_string(index=False))
        print()
    
except Exception as e:
    print(f"✗ Error executing query: {e}")
    exit(1)

# Sample Data from Each Table
print("\n" + "=" * 80)
print("SAMPLE DATA FROM EACH TABLE:")
print("=" * 80)

tables = ['customers', 'products', 'orders', 'order_items']
for table in tables:
    print(f"\n{table.upper()} (first 2 rows):")
    print("-" * 80)
    df = pd.read_sql_query(f"SELECT * FROM {table} LIMIT 2", connection)
    print(df.to_string(index=False))

# Data Quality Check
print("\n" + "=" * 80)
print("DATA QUALITY CHECK (Null Values):")
print("=" * 80)

quality_query = """
    SELECT 
        'customers' as table_name,
        SUM(CASE WHEN customer_id IS NULL THEN 1 ELSE 0 END) as null_count
    FROM customers
    UNION ALL
    SELECT 'products', SUM(CASE WHEN product_id IS NULL THEN 1 ELSE 0 END) FROM products
    UNION ALL
    SELECT 'orders', SUM(CASE WHEN order_id IS NULL THEN 1 ELSE 0 END) FROM orders
    UNION ALL
    SELECT 'order_items', SUM(CASE WHEN order_id IS NULL THEN 1 ELSE 0 END) FROM order_items
"""

df = pd.read_sql_query(quality_query, connection)
print("\nNull values in primary keys:")
print(df.to_string(index=False))

# Summary Statistics
print("\n" + "=" * 80)
print("KEY INSIGHTS:")
print("=" * 80)

# Calculate key metrics
cursor = connection.cursor()

cursor.execute("SELECT COUNT(DISTINCT customer_id) FROM orders")
customers_with_orders = cursor.fetchone()[0]

cursor.execute("SELECT COUNT(DISTINCT order_id) FROM orders")
total_orders = cursor.fetchone()[0]

cursor.execute("SELECT COUNT(*) FROM order_items")
total_items = cursor.fetchone()[0]

cursor.execute("SELECT ROUND(SUM(price), 2) FROM order_items")
total_revenue = cursor.fetchone()[0]

cursor.execute("SELECT ROUND(AVG(items_per_order), 2) FROM (SELECT COUNT(*) as items_per_order FROM order_items GROUP BY order_id)")
avg_items = cursor.fetchone()[0]

cursor.execute("SELECT ROUND(COUNT(*) * 1.0 / COUNT(DISTINCT order_id), 2) FROM order_items")
items_per_order = cursor.fetchone()[0]

print(f"""
📊 DATASET SUMMARY:
  • Total Customers (with orders): {customers_with_orders:,}
  • Total Orders: {total_orders:,}
  • Total Order Items: {total_items:,}
  • Total Revenue: ${total_revenue:,.2f}
  • Average Items per Order: {items_per_order}
  • Date Range: 2016-2018 (Brazilian E-Commerce)
  
✓ Data is ready for machine learning!
""")

connection.close()

print("=" * 80)
print("✓ STEP 3 COMPLETE - Data Explored Successfully!")
print("=" * 80)
print("\n📊 Key findings saved to terminal output")
print("Next: STEP 4 - Apriori Association Rules Mining")