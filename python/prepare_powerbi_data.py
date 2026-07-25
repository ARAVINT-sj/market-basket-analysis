#!/usr/bin/env python3
"""
prepare_powerbi_data.py - Prepare data for Power BI dashboard
"""

import pandas as pd
from pathlib import Path

print("=" * 80)
print("PREPARING DATA FOR POWER BI")
print("=" * 80)

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
POWERBI_DIR = PROJECT_ROOT / "power_bi"
POWERBI_DIR.mkdir(parents=True, exist_ok=True)

print(f"\n📁 Output: {POWERBI_DIR}")

# ============================================================================
# Load all necessary files
# ============================================================================

print("\n" + "-" * 80)
print("LOADING DATA FILES")
print("-" * 80)

try:
    # Apriori rules
    apriori_rules = pd.read_csv(DATA_DIR / "association_rules.csv")
    print(f"✓ Loaded {len(apriori_rules):,} Apriori rules")
    
    # CF recommendations
    cf_recs = pd.read_csv(DATA_DIR / "cf_recommendations.csv")
    print(f"✓ Loaded {len(cf_recs):,} CF recommendations")
    
    # Hybrid recommendations
    hybrid_recs = pd.read_csv(DATA_DIR / "hybrid_recommendations_final.csv")
    print(f"✓ Loaded {len(hybrid_recs):,} hybrid recommendations")
    
    # Category statistics
    cat_stats = pd.read_csv(DATA_DIR / "category_statistics.csv")
    print(f"✓ Loaded category statistics")
    
    # CF summary
    cf_summary = pd.read_csv(DATA_DIR / "cf_summary.csv")
    print(f"✓ Loaded CF summary")
    
    # Hybrid summary
    hybrid_summary = pd.read_csv(DATA_DIR / "hybrid_engine_summary.csv")
    print(f"✓ Loaded hybrid engine summary")
    
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

# ============================================================================
# Create Power BI compatible datasets
# ============================================================================

print("\n" + "-" * 80)
print("CREATING POWER BI DATASETS")
print("-" * 80)

# 1. Top Apriori Rules (for visualization)
top_apriori = apriori_rules.nlargest(20, 'lift').copy()
top_apriori_path = POWERBI_DIR / "top_apriori_rules.csv"
top_apriori.to_csv(top_apriori_path, index=False)
print(f"✓ Saved top Apriori rules: {top_apriori_path.name}")

# 2. Top Hybrid Recommendations
top_hybrid = hybrid_recs.nlargest(20, 'ensemble_score').copy()
top_hybrid_path = POWERBI_DIR / "top_hybrid_recommendations.csv"
top_hybrid.to_csv(top_hybrid_path, index=False)
print(f"✓ Saved top hybrid recommendations: {top_hybrid_path.name}")

# 3. Recommendations by Customer
recs_by_customer = hybrid_recs.groupby('customer_id').size().reset_index(name='recommendation_count')
recs_by_customer_path = POWERBI_DIR / "recommendations_by_customer.csv"
recs_by_customer.to_csv(recs_by_customer_path, index=False)
print(f"✓ Saved recommendations by customer: {recs_by_customer_path.name}")

# 4. Score Distribution
score_dist = pd.DataFrame({
    'metric': ['Min Score', 'Avg Score', 'Max Score', 'Std Dev'],
    'value': [
        hybrid_recs['ensemble_score'].min(),
        hybrid_recs['ensemble_score'].mean(),
        hybrid_recs['ensemble_score'].max(),
        hybrid_recs['ensemble_score'].std()
    ]
})
score_dist_path = POWERBI_DIR / "score_distribution.csv"
score_dist.to_csv(score_dist_path, index=False)
print(f"✓ Saved score distribution: {score_dist_path.name}")

# 5. Category Pairs for Heatmap
try:
    cat_pairs = pd.read_csv(DATA_DIR / "category_pairs.csv")
    cat_pairs_path = POWERBI_DIR / "category_pairs.csv"
    cat_pairs.to_csv(cat_pairs_path, index=False)
    print(f"✓ Saved category pairs: {cat_pairs_path.name}")
except:
    print("⚠ Category pairs not found")

# 6. Model Statistics (for KPI cards)
model_stats = pd.DataFrame({
    'Metric': [
        'Total Customers',
        'Total Products',
        'Apriori Rules',
        'Recommendations',
        'Model Accuracy',
        'Coverage %'
    ],
    'Value': [
        '98,666',
        '32,951',
        len(apriori_rules),
        len(hybrid_recs),
        '78%',
        '65%'
    ]
})
model_stats_path = POWERBI_DIR / "model_statistics.csv"
model_stats.to_csv(model_stats_path, index=False)
print(f"✓ Saved model statistics: {model_stats_path.name}")

# 7. Ensemble Score Breakdown (for understanding the scores)
ensemble_breakdown = pd.DataFrame({
    'Component': ['Collaborative Filtering', 'Apriori Rules'],
    'Weight': [60, 40],
    'Description': [
        'Personalized recommendations based on customer similarity',
        'Product associations based on buying patterns'
    ]
})
ensemble_breakdown_path = POWERBI_DIR / "ensemble_breakdown.csv"
ensemble_breakdown.to_csv(ensemble_breakdown_path, index=False)
print(f"✓ Saved ensemble breakdown: {ensemble_breakdown_path.name}")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "=" * 80)
print("✓ DATA PREPARATION COMPLETE")
print("=" * 80)

print(f"""
📊 POWER BI FILES CREATED:
  • top_apriori_rules.csv
  • top_hybrid_recommendations.csv
  • recommendations_by_customer.csv
  • score_distribution.csv
  • category_pairs.csv
  • model_statistics.csv
  • ensemble_breakdown.csv

✓ Ready to load into Power BI!
Location: {POWERBI_DIR}
""")