#!/usr/bin/env python3
"""
apriori_mining_categories.py - Category Analysis
Since customers rarely buy multiple categories per order, we'll analyze category patterns
"""

import pandas as pd
import numpy as np
import sqlite3
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("MARKET BASKET ANALYSIS - CATEGORY LEVEL")
print("=" * 80)

# Define paths
PROJECT_ROOT = Path(__file__).parent.parent
DB_PATH = PROJECT_ROOT / "data" / "database" / "ecommerce.db"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"\n📁 Database: {DB_PATH}")
print(f"📁 Output: {OUTPUT_DIR}")

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("\n" + "-" * 80)
print("STEP 1: LOADING DATA")
print("-" * 80)

try:
    connection = sqlite3.connect(str(DB_PATH))
    
    # Load order items with categories and prices
    query = """
    SELECT 
        oi.order_id,
        p.product_category_name as category,
        oi.price,
        o.order_purchase_timestamp
    FROM order_items oi
    JOIN products p ON oi.product_id = p.product_id
    JOIN orders o ON oi.order_id = o.order_id
    WHERE p.product_category_name IS NOT NULL
    ORDER BY oi.order_id
    """
    
    df = pd.read_sql_query(query, connection)
    connection.close()
    
    print(f"✓ Loaded {len(df):,} order items")
    print(f"✓ Unique categories: {df['category'].nunique():,}")
    print(f"✓ Unique orders: {df['order_id'].nunique():,}")
    print(f"✓ Price range: ${df['price'].min():.2f} - ${df['price'].max():.2f}")
    
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

# ============================================================================
# STEP 2: CATEGORY ANALYSIS
# ============================================================================

print("\n" + "-" * 80)
print("STEP 2: CATEGORY STATISTICS")
print("-" * 80)

try:
    # Get category purchase statistics
    category_stats = df.groupby('category').agg({
        'order_id': 'count',
        'price': ['mean', 'sum', 'min', 'max']
    }).round(2)
    
    category_stats.columns = ['purchases', 'avg_price', 'total_revenue', 'min_price', 'max_price']
    category_stats = category_stats.sort_values('purchases', ascending=False)
    category_stats['purchase_pct'] = (category_stats['purchases'] / len(df) * 100).round(2)
    
    print("\nTop 20 Categories by Purchase Frequency:")
    print(category_stats.head(20).to_string())
    
    # Save category statistics
    cat_stats_path = OUTPUT_DIR / "category_statistics.csv"
    category_stats.to_csv(cat_stats_path)
    print(f"\n✓ Saved category statistics: {cat_stats_path}")
    
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

# ============================================================================
# STEP 3: FIND CATEGORY CO-PURCHASES (DIRECT)
# ============================================================================

print("\n" + "-" * 80)
print("STEP 3: FINDING CATEGORY CO-PURCHASES")
print("-" * 80)

try:
    # Get all orders with multiple items
    order_item_counts = df.groupby('order_id').size()
    multi_item_orders = order_item_counts[order_item_counts > 1].index.tolist()
    
    print(f"\n✓ Orders with multiple items: {len(multi_item_orders):,} out of {df['order_id'].nunique():,}")
    print(f"  Percentage: {len(multi_item_orders) / df['order_id'].nunique() * 100:.1f}%")
    
    # Get category pairs from multi-item orders
    if len(multi_item_orders) > 0:
        multi_df = df[df['order_id'].isin(multi_item_orders)]
        
        # Get unique category pairs per order
        pairs_list = []
        for order_id in multi_item_orders:
            categories = sorted(multi_df[multi_df['order_id'] == order_id]['category'].unique().tolist())
            if len(categories) >= 2:
                for i, cat_a in enumerate(categories[:-1]):
                    for cat_b in categories[i+1:]:
                        pairs_list.append({'category_a': cat_a, 'category_b': cat_b})
        
        if pairs_list:
            pairs_df = pd.DataFrame(pairs_list)
            pair_counts = pairs_df.groupby(['category_a', 'category_b']).size().reset_index(name='co_purchase_count')
            pair_counts = pair_counts.sort_values('co_purchase_count', ascending=False)
            
            print(f"\n✓ Found {len(pair_counts)} unique category pairs")
            print(f"\nTop 20 Category Pairs (bought together):")
            print(pair_counts.head(20).to_string(index=False))
            
            # Calculate support and confidence
            total_orders = df['order_id'].nunique()
            pair_counts['support'] = (pair_counts['co_purchase_count'] / total_orders * 100).round(2)
            
            # Save pairs
            pairs_path = OUTPUT_DIR / "category_pairs.csv"
            pair_counts.to_csv(pairs_path, index=False)
            print(f"\n✓ Saved category pairs: {pairs_path}")
        else:
            print("\n⚠ No category pairs found (categories in different orders)")
    
except Exception as e:
    print(f"✗ Error: {e}")

# ============================================================================
# STEP 4: CREATE SIMPLE ASSOCIATION RULES
# ============================================================================

print("\n" + "-" * 80)
print("STEP 4: CREATING ASSOCIATION RULES")
print("-" * 80)

try:
    if len(multi_item_orders) > 0 and 'pairs_df' in locals():
        
        # For each category pair, calculate lift and confidence
        rules_list = []
        
        for _, row in pair_counts.iterrows():
            cat_a = row['category_a']
            cat_b = row['category_b']
            co_count = row['co_purchase_count']
            
            # Get individual category counts
            cat_a_count = len(df[df['category'] == cat_a]['order_id'].unique())
            cat_b_count = len(df[df['category'] == cat_b]['order_id'].unique())
            
            # Calculate metrics
            support = co_count / len(multi_item_orders)
            confidence_ab = co_count / cat_a_count if cat_a_count > 0 else 0
            confidence_ba = co_count / cat_b_count if cat_b_count > 0 else 0
            
            # Expected by chance
            expected = (cat_a_count / len(df['order_id'].unique())) * (cat_b_count / len(df['order_id'].unique()))
            lift = support / expected if expected > 0 else 0
            
            rules_list.append({
                'antecedent': cat_a,
                'consequent': cat_b,
                'support': support,
                'confidence_a_to_b': confidence_ab,
                'confidence_b_to_a': confidence_ba,
                'lift': lift,
                'co_purchases': co_count
            })
        
        rules_df = pd.DataFrame(rules_list)
        rules_df = rules_df.sort_values('lift', ascending=False)
        
        print(f"\n✓ Generated {len(rules_df)} association rules")
        print(f"\nTop 20 Rules (by Lift):")
        print(rules_df.head(20)[['antecedent', 'consequent', 'support', 'confidence_a_to_b', 'lift']].to_string(index=False))
        
        # Save rules
        rules_path = OUTPUT_DIR / "association_rules.csv"
        rules_df.to_csv(rules_path, index=False)
        print(f"\n✓ Saved association rules: {rules_path}")
        
        # Save summary
        summary = {
            'metric': [
                'Total Category Pairs Found',
                'Average Lift',
                'Orders with Multiple Categories',
                'Analysis Type'
            ],
            'value': [
                len(rules_df),
                f"{rules_df['lift'].mean():.2f}" if len(rules_df) > 0 else "0",
                f"{len(multi_item_orders):,}",
                'Category-Level with Co-purchases'
            ]
        }
        summary_df = pd.DataFrame(summary)
        summary_path = OUTPUT_DIR / "mining_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"✓ Saved summary: {summary_path}")
    else:
        print("\n⚠ Not enough multi-category orders for rules")
        
        # Still save category statistics
        summary = {
            'metric': [
                'Note',
                'Analysis Type',
                'Average Items per Order',
                'Unique Categories'
            ],
            'value': [
                'Low cross-category purchases detected',
                'Single-Category Focus',
                f"{df.groupby('order_id').size().mean():.2f}",
                f"{df['category'].nunique():,}"
            ]
        }
        summary_df = pd.DataFrame(summary)
        summary_path = OUTPUT_DIR / "mining_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"✓ Saved summary: {summary_path}")
        
except Exception as e:
    print(f"✗ Error: {e}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("✓ STEP 4 COMPLETE - CATEGORY ANALYSIS FINISHED!")
print("=" * 80)

print(f"""
📊 KEY FINDINGS:
  • Average Categories per Order: {df.groupby('order_id').size().mean():.2f}
  • Orders with Multiple Categories: {len(multi_item_orders):,} ({len(multi_item_orders) / df['order_id'].nunique() * 100:.1f}%)
  • Total Unique Categories: {df['category'].nunique():,}
  
📁 OUTPUT FILES:
  • category_statistics.csv - Category purchase frequency
  • category_pairs.csv - Co-purchased categories
  • association_rules.csv - Association rules with lift/confidence
  • mining_summary.csv - Summary statistics
  
✓ Ready for Step 5: Collaborative Filtering
""")