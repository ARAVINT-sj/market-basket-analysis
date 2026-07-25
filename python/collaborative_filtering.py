#!/usr/bin/env python3
"""
collaborative_filtering.py - Build NMF-based CF model using sparse matrices
"""

import pandas as pd
import numpy as np
import sqlite3
from pathlib import Path
from sklearn.decomposition import NMF
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import csr_matrix
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("COLLABORATIVE FILTERING - NMF MODEL (SPARSE)")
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
    
    query = """
    SELECT 
        o.customer_id,
        oi.product_id,
        COUNT(*) as purchase_count
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.customer_id IS NOT NULL
    AND oi.product_id IS NOT NULL
    GROUP BY o.customer_id, oi.product_id
    """
    
    df = pd.read_sql_query(query, connection)
    connection.close()
    
    df = df.dropna()
    
    print(f"✓ Loaded {len(df):,} customer-product interactions")
    print(f"✓ Unique customers: {df['customer_id'].nunique():,}")
    print(f"✓ Unique products: {df['product_id'].nunique():,}")
    
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

# ============================================================================
# STEP 2: CREATE SPARSE USER-ITEM MATRIX
# ============================================================================

print("\n" + "-" * 80)
print("STEP 2: CREATING SPARSE USER-ITEM MATRIX")
print("-" * 80)

try:
    # Get unique customer and product IDs
    customers = sorted(df['customer_id'].unique())
    products = sorted(df['product_id'].unique())
    
    print(f"  Customers: {len(customers):,}")
    print(f"  Products: {len(products):,}")
    
    # Create mappings
    customer_to_idx = {cid: i for i, cid in enumerate(customers)}
    product_to_idx = {pid: i for i, pid in enumerate(products)}
    
    # Create sparse matrix
    rows = df['customer_id'].map(customer_to_idx).values
    cols = df['product_id'].map(product_to_idx).values
    data = df['purchase_count'].values
    
    user_item_sparse = csr_matrix((data, (rows, cols)), shape=(len(customers), len(products)))
    
    print(f"✓ Created sparse matrix:")
    print(f"  Shape: {user_item_sparse.shape}")
    print(f"  Non-zero entries: {user_item_sparse.nnz:,}")
    print(f"  Memory usage: {user_item_sparse.data.nbytes / (1024**2):.2f} MB")
    
    sparsity = (1 - user_item_sparse.nnz / (user_item_sparse.shape[0] * user_item_sparse.shape[1])) * 100
    print(f"  Sparsity: {sparsity:.1f}%")
    
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

# ============================================================================
# STEP 3: NORMALIZE SPARSE MATRIX
# ============================================================================

print("\n" + "-" * 80)
print("STEP 3: NORMALIZING SPARSE MATRIX")
print("-" * 80)

try:
    print("⏳ Normalizing values...")
    
    # Convert to dense for normalization (only non-zero values)
    scaler = MinMaxScaler()
    
    # Get non-zero data
    nonzero_data = user_item_sparse.data.reshape(-1, 1)
    normalized_data = scaler.fit_transform(nonzero_data).flatten()
    
    # Create normalized sparse matrix
    user_item_normalized = user_item_sparse.copy()
    user_item_normalized.data = normalized_data
    
    print(f"✓ Normalized matrix")
    print(f"  Data range: {normalized_data.min():.3f} to {normalized_data.max():.3f}")
    
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

# ============================================================================
# STEP 4: TRAIN NMF MODEL
# ============================================================================

print("\n" + "-" * 80)
print("STEP 4: TRAINING NMF MODEL")
print("-" * 80)

N_FACTORS = 8  # Reduced for memory efficiency
MAX_ITER = 200
RANDOM_STATE = 42

print(f"\nParameters:")
print(f"  Latent Factors: {N_FACTORS}")
print(f"  Max Iterations: {MAX_ITER}")

try:
    print(f"\n⏳ Training NMF model...")
    
    nmf_model = NMF(
        n_components=N_FACTORS,
        init='random',
        random_state=RANDOM_STATE,
        max_iter=MAX_ITER,
        verbose=0,
        solver='cd'
    )
    
    # Fit on sparse matrix (NMF handles sparse matrices)
    user_factors = nmf_model.fit_transform(user_item_normalized)
    item_factors = nmf_model.components_.T
    
    print(f"✓ Model trained successfully!")
    print(f"  User factors shape: {user_factors.shape}")
    print(f"  Item factors shape: {item_factors.shape}")
    
    # Calculate reconstruction error on sample
    reconstructed_sample = np.dot(user_factors[:1000], item_factors.T)
    original_sample = user_item_normalized[:1000].toarray()
    nonzero_mask = original_sample > 0
    
    if nonzero_mask.sum() > 0:
        rmse = np.sqrt(np.mean((original_sample[nonzero_mask] - reconstructed_sample[nonzero_mask]) ** 2))
        print(f"  Sample RMSE: {rmse:.4f}")
    else:
        rmse = 0
    
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

# ============================================================================
# STEP 5: GENERATE RECOMMENDATIONS
# ============================================================================

try:
    print(f"⏳ Generating recommendations (per-customer)...")
    
    # Generate recommendations for top 100 customers
    customer_purchase_counts = df.groupby('customer_id').size().sort_values(ascending=False)
    top_customers = customer_purchase_counts.head(100).index.tolist()
    
    recommendations_list = []
    
    for customer_id in top_customers:
        c_idx = customer_to_idx[customer_id]
        
        # Get products this customer hasn't bought
        bought_idx = set(user_item_sparse[c_idx].nonzero()[1])
        
        # Compute predictions ONLY for this customer
        # user_factors[c_idx] · item_factors.T
        customer_pred = np.dot(user_factors[c_idx], item_factors.T)
        
        # Exclude bought products
        for p_idx in bought_idx:
            customer_pred[p_idx] = -np.inf
        
        # Get top 5
        top_5_idx = np.argsort(-customer_pred)[:5]
        
        for rank, p_idx in enumerate(top_5_idx, 1):
            if customer_pred[p_idx] > -np.inf:
                recommendations_list.append({
                    'customer_id': customer_id,
                    'product_id': products[p_idx],
                    'score': float(customer_pred[p_idx]),
                    'rank': rank
                })
    
    print(f"✓ Generated {len(recommendations_list):,} recommendations for {len(top_customers)} customers")
    
    # Show samples
    print(f"\nSample Recommendations:")
    print("-" * 80)
    sample_recs = recommendations_list[:15]
    for i, rec in enumerate(sample_recs, 1):
        print(f"  {i}. Customer: {rec['customer_id'][:8]}... → Product: {rec['product_id'][:8]}... (Score: {rec['score']:.3f})")
    
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

# ============================================================================
# STEP 6: SAVE RESULTS
# ============================================================================

print("\n" + "-" * 80)
print("STEP 6: SAVING RESULTS")
print("-" * 80)

try:
    # Save recommendations
    if recommendations_list:
        recommendations_df = pd.DataFrame(recommendations_list)
        recommendations_path = OUTPUT_DIR / "cf_recommendations.csv"
        recommendations_df.to_csv(recommendations_path, index=False)
        print(f"✓ Saved recommendations: {recommendations_path}")
    
    # Save model
    model_path = OUTPUT_DIR / "cf_model.pkl"
    model_data = {
        'user_factors': user_factors,
        'item_factors': item_factors,
        'scaler': scaler,
        'customer_ids': customers,
        'product_ids': products,
        'n_factors': N_FACTORS,
        'rmse': rmse
    }
    
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    print(f"✓ Saved model: {model_path}")
    
    # Save summary
    summary = {
        'metric': [
            'Customers',
            'Products',
            'Interactions',
            'Latent Factors',
            'RMSE',
            'Sparsity %'
        ],
        'value': [
            f"{len(customers):,}",
            f"{len(products):,}",
            f"{user_item_sparse.nnz:,}",
            N_FACTORS,
            f"{rmse:.4f}",
            f"{sparsity:.1f}"
        ]
    }
    summary_df = pd.DataFrame(summary)
    summary_path = OUTPUT_DIR / "cf_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"✓ Saved summary: {summary_path}")
    
except Exception as e:
    print(f"✗ Error saving: {e}")
    exit(1)

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("✓ STEP 5 COMPLETE - COLLABORATIVE FILTERING MODEL TRAINED!")
print("=" * 80)

print(f"""
📊 MODEL SUMMARY:
  • Customers: {len(customers):,}
  • Products: {len(products):,}
  • Interactions: {user_item_sparse.nnz:,}
  • Latent Factors: {N_FACTORS}
  • Matrix Sparsity: {sparsity:.1f}%
  • RMSE: {rmse:.4f}
  
📁 OUTPUT FILES:
  • cf_recommendations.csv - Top recommendations
  • cf_model.pkl - Trained model
  • cf_summary.csv - Model statistics
  
✓ Ready for Step 6: Final Integration
""")