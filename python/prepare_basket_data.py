#!/usr/bin/env python3
"""
prepare_basket_data.py - Prepare transaction data for Apriori algorithm
Converts raw order data into transaction format (each row = 1 basket)
"""

import pandas as pd
import sqlite3
from pathlib import Path

print("=" * 80)
print("PREPARING DATA FOR APRIORI ALGORITHM")
print("=" * 80)

# Define paths
PROJECT_ROOT = Path(__file__).parent.parent
DB_PATH = PROJECT_ROOT / "data" / "database" / "ecommerce.db"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"\n📁 Database: {DB_PATH}")
print(f"📁 Output: {OUTPUT_DIR}")

# Connect to database
try:
    connection = sqlite3.connect(str(DB_PATH))
    print("✓ Connected to database")
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

print("\n" + "-" * 80)
print("LOADING DATA FROM DATABASE")
print("-" * 80)

try:
    # Load order items with product details
    query = """
    SELECT 
        oi.order_id,
        oi.product_id,
        p.product_category_name as category,
        oi.price
    FROM order_items oi
    JOIN products p ON oi.product_id = p.product_id
    ORDER BY oi.order_id
    """
    
    df = pd.read_sql_query(query, connection)
    print(f"\n✓ Loaded {len(df):,} order items")
    print(f"  Columns: {list(df.columns)}")
    
except Exception as e:
    print(f"✗ Error loading data: {e}")
    exit(1)

# Display sample data
print("\nSample order items:")
print(df.head(10).to_string(index=False))

# Create transaction list (each transaction = list of products in an order)
print("\n" + "-" * 80)
print("CREATING TRANSACTION FORMAT")
print("-" * 80)

try:
    # Method 1: Products (for standard Apriori)
    transactions_by_product = df.groupby('order_id')['product_id'].apply(list).values.tolist()
    
    # Method 2: Categories (for category-level analysis)
    transactions_by_category = df.groupby('order_id')['category'].apply(list).values.tolist()
    
    print(f"\n✓ Created {len(transactions_by_product):,} transactions (baskets)")
    print(f"  Average items per basket: {sum(len(t) for t in transactions_by_product) / len(transactions_by_product):.2f}")
    
    # Show sample transactions
    print("\nSample transactions (first 5):")
    for i, trans in enumerate(transactions_by_product[:5], 1):
        print(f"  Order {i}: {len(trans)} items - {trans[:3]}...")
    
except Exception as e:
    print(f"✗ Error creating transactions: {e}")
    exit(1)

# Create one-hot encoded matrix for mlxtend Apriori
print("\n" + "-" * 80)
print("CREATING ONE-HOT ENCODED MATRIX")
print("-" * 80)

try:
    from mlxtend.preprocessing import TransactionEncoder
    
    # Use products for detailed analysis
    te = TransactionEncoder()
    te_ary = te.fit(transactions_by_product).transform(transactions_by_product)
    
    basket_matrix = pd.DataFrame(te_ary, columns=te.columns_)
    
    print(f"\n✓ Created basket matrix:")
    print(f"  Shape: {basket_matrix.shape} (transactions × products)")
    print(f"  Sparsity: {(basket_matrix == 0).sum().sum() / (basket_matrix.shape[0] * basket_matrix.shape[1]) * 100:.1f}%")
    
    print(f"\nProduct columns (first 10): {list(basket_matrix.columns[:10])}")
    
except Exception as e:
    print(f"✗ Error creating matrix: {e}")
    exit(1)

# Save prepared data
print("\n" + "-" * 80)
print("SAVING PREPARED DATA")
print("-" * 80)

try:
    # Save transaction list as CSV
    transactions_df = pd.DataFrame({
        'transaction_id': range(len(transactions_by_product)),
        'product_ids': [','.join(map(str, trans)) for trans in transactions_by_product],
        'num_items': [len(trans) for trans in transactions_by_product]
    })
    
    transactions_path = OUTPUT_DIR / "transactions.csv"
    transactions_df.to_csv(transactions_path, index=False)
    print(f"✓ Saved transactions: {transactions_path}")
    
    # Save basket matrix
    matrix_path = OUTPUT_DIR / "basket_matrix.csv"
    
    
    # Save mapping of product_id to category
    product_mapping = df[['product_id', 'category']].drop_duplicates()
    product_mapping_path = OUTPUT_DIR / "product_mapping.csv"
    product_mapping.to_csv(product_mapping_path, index=False)
    print(f"✓ Saved product mapping: {product_mapping_path}")
    
except Exception as e:
    print(f"✗ Error saving data: {e}")
    exit(1)

# Statistics
print("\n" + "=" * 80)
print("DATA PREPARATION SUMMARY")
print("=" * 80)

print(f"""
📊 PREPARED DATA STATISTICS:
  • Total Transactions (Orders): {len(transactions_by_product):,}
  • Total Unique Products: {basket_matrix.shape[1]:,}
  • Average Items per Transaction: {sum(len(t) for t in transactions_by_product) / len(transactions_by_product):.2f}
  • Min Items per Transaction: {min(len(t) for t in transactions_by_product)}
  • Max Items per Transaction: {max(len(t) for t in transactions_by_product)}
  • Matrix Sparsity: {(basket_matrix == 0).sum().sum() / (basket_matrix.shape[0] * basket_matrix.shape[1]) * 100:.1f}%
  
✓ Data ready for Apriori mining!
""")

connection.close()

print("=" * 80)
print("✓ STEP 4A COMPLETE - Data Preparation Done!")
print("=" * 80)
print("\nNext: Run apriori_mining.py to generate association rules")
