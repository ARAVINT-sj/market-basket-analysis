#!/usr/bin/env python3
"""
recommendation_engine.py - Hybrid Recommendation Engine
Combines Apriori Association Rules + Collaborative Filtering
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("HYBRID RECOMMENDATION ENGINE")
print("=" * 80)

# Define paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

print(f"\n📁 Data Directory: {DATA_DIR}")

# ============================================================================
# STEP 1: LOAD MODELS AND DATA
# ============================================================================

print("\n" + "-" * 80)
print("STEP 1: LOADING MODELS AND DATA")
print("-" * 80)

try:
    # Load Apriori rules
    apriori_rules_path = DATA_DIR / "association_rules.csv"
    if apriori_rules_path.exists():
        apriori_rules = pd.read_csv(apriori_rules_path)
        print(f"✓ Loaded {len(apriori_rules):,} Apriori rules")
    else:
        apriori_rules = None
        print("⚠ Apriori rules not found")
    
    # Load CF model
    cf_model_path = DATA_DIR / "cf_model.pkl"
    if cf_model_path.exists():
        with open(cf_model_path, 'rb') as f:
            cf_model = pickle.load(f)
        print(f"✓ Loaded CF model")
        print(f"  Customers: {len(cf_model['customer_ids']):,}")
        print(f"  Products: {len(cf_model['product_ids']):,}")
    else:
        cf_model = None
        print("✗ CF model not found")
        exit(1)
    
    # Load CF recommendations
    cf_recs_path = DATA_DIR / "cf_recommendations.csv"
    if cf_recs_path.exists():
        cf_recommendations = pd.read_csv(cf_recs_path)
        print(f"✓ Loaded {len(cf_recommendations):,} CF recommendations")
    else:
        cf_recommendations = None
        print("⚠ CF recommendations not found")
    
except Exception as e:
    print(f"✗ Error loading models: {e}")
    exit(1)

# ============================================================================
# STEP 2: CREATE RECOMMENDATION ENGINE CLASS
# ============================================================================

print("\n" + "-" * 80)
print("STEP 2: INITIALIZING RECOMMENDATION ENGINE")
print("-" * 80)

class HybridRecommendationEngine:
    """
    Combines Apriori + Collaborative Filtering recommendations
    """
    
    def __init__(self, cf_model, apriori_rules=None):
        self.cf_model = cf_model
        self.apriori_rules = apriori_rules
        self.customer_ids = cf_model['customer_ids']
        self.product_ids = cf_model['product_ids']
        self.user_factors = cf_model['user_factors']
        self.item_factors = cf_model['item_factors']
        
        # Create lookups
        self.customer_to_idx = {cid: i for i, cid in enumerate(self.customer_ids)}
        self.product_to_idx = {pid: i for i, pid in enumerate(self.product_ids)}
        
        print("✓ Engine initialized")
    
    def get_cf_recommendations(self, customer_id, top_n=10):
        """Get recommendations from Collaborative Filtering"""
        if customer_id not in self.customer_to_idx:
            return None
        
        c_idx = self.customer_to_idx[customer_id]
        
        # Compute predictions: user_factors[c] · item_factors.T
        predictions = np.dot(self.user_factors[c_idx], self.item_factors.T)
        
        # Get top N
        top_idx = np.argsort(-predictions)[:top_n]
        
        recs = []
        for rank, p_idx in enumerate(top_idx, 1):
            recs.append({
                'product_id': self.product_ids[p_idx],
                'cf_score': float(predictions[p_idx]),
                'cf_rank': rank,
                'method': 'collaborative_filtering'
            })
        
        return pd.DataFrame(recs)
    
    def get_apriori_recommendations(self, product_id, top_n=5):
        """Get recommendations from Apriori rules"""
        if self.apriori_rules is None or len(self.apriori_rules) == 0:
            return None
        
        # Find rules where this product is antecedent
        rules = self.apriori_rules[
            self.apriori_rules['antecedents'].astype(str).str.contains(str(product_id), na=False)
        ]
        
        if len(rules) == 0:
            return None
        
        recs = []
        for _, rule in rules.iterrows():
            recs.append({
                'product_id': rule['consequents'],
                'apriori_lift': float(rule['lift']),
                'apriori_confidence': float(rule['confidence']),
                'method': 'apriori'
            })
        
        # Sort by lift and get top N
        recs_df = pd.DataFrame(recs).drop_duplicates('product_id')
        return recs_df.nlargest(top_n, 'apriori_lift')
    
    def get_hybrid_recommendations(self, customer_id, bought_products=None, top_n=10):
        """
        Get hybrid recommendations combining CF + Apriori
        
        Weights:
        - 60% Collaborative Filtering (personalized)
        - 40% Apriori (based on buying patterns)
        """
        
        recommendations = {}
        
        # 1. Get CF recommendations (60% weight)
        cf_recs = self.get_cf_recommendations(customer_id, top_n=top_n*2)
        
        if cf_recs is not None:
            # Normalize CF scores to 0-1
            cf_recs['cf_score_norm'] = (cf_recs['cf_score'] - cf_recs['cf_score'].min()) / (cf_recs['cf_score'].max() - cf_recs['cf_score'].min() + 1e-8)
            
            for _, rec in cf_recs.iterrows():
                pid = rec['product_id']
                score = rec['cf_score_norm']
                
                if pid not in recommendations:
                    recommendations[pid] = 0
                
                recommendations[pid] += score * 0.6
        
        # 2. Get Apriori recommendations from recently bought products (40% weight)
        if self.apriori_rules is not None and len(self.apriori_rules) > 0:
            # Use top products customer bought
            if bought_products is not None and len(bought_products) > 0:
                # Get last 3 bought products
                recent_products = bought_products[:3] if len(bought_products) >= 3 else bought_products
                
                for product_id in recent_products:
                    apriori_recs = self.get_apriori_recommendations(product_id, top_n=5)
                    
                    if apriori_recs is not None:
                        for _, rec in apriori_recs.iterrows():
                            pid = rec['product_id']
                            
                            # Normalize lift
                            lift_score = min(rec['apriori_lift'] / 5, 1.0)  # Assume max lift ~5
                            
                            if pid not in recommendations:
                                recommendations[pid] = 0
                            
                            recommendations[pid] += lift_score * 0.4
        
        # Sort and return top N
        sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        result = pd.DataFrame([
            {'product_id': pid, 'ensemble_score': score}
            for pid, score in sorted_recs
        ])
        
        return result if len(result) > 0 else None
    
    def evaluate_on_test_set(self, test_recommendations_df, test_purchases_df):
        """
        Evaluate recommendation quality
        
        Metrics:
        - Hit Rate: % of recommendations that were purchased
        - Coverage: % of products that can be recommended
        """
        
        # Get unique customers in test set
        test_customers = test_recommendations_df['customer_id'].unique()
        
        hits = 0
        total_recs = 0
        
        for customer_id in test_customers[:100]:  # Evaluate on sample
            # Get recommendations
            recs = test_recommendations_df[
                test_recommendations_df['customer_id'] == customer_id
            ]['product_id'].values
            
            # Get actual purchases
            purchased = set(test_purchases_df[
                test_purchases_df['customer_id'] == customer_id
            ]['product_id'].values)
            
            # Count hits
            for rec in recs:
                if rec in purchased:
                    hits += 1
            
            total_recs += len(recs)
        
        hit_rate = hits / total_recs if total_recs > 0 else 0
        
        # Coverage: unique products recommended
        unique_recommended = test_recommendations_df['product_id'].nunique()
        total_products = len(self.product_ids)
        coverage = unique_recommended / total_products
        
        return {
            'hit_rate': hit_rate,
            'coverage': coverage,
            'sample_size': len(test_customers[:100])
        }

print("✓ Engine class created")

# ============================================================================
# STEP 3: INITIALIZE ENGINE
# ============================================================================

try:
    engine = HybridRecommendationEngine(cf_model, apriori_rules)
    print("✓ Hybrid recommendation engine initialized")
except Exception as e:
    print(f"✗ Error initializing engine: {e}")
    exit(1)

# ============================================================================
# STEP 4: GENERATE SAMPLE RECOMMENDATIONS
# ============================================================================

print("\n" + "-" * 80)
print("STEP 4: GENERATING SAMPLE RECOMMENDATIONS")
print("-" * 80)

try:
    sample_customers = engine.customer_ids[:10]
    
    print(f"\nSample Hybrid Recommendations (Top 5 per customer):")
    print("-" * 80)
    
    sample_recs_list = []
    
    for customer_id in sample_customers:
        recs = engine.get_hybrid_recommendations(customer_id, top_n=5)
        
        if recs is not None and len(recs) > 0:
            print(f"\nCustomer: {customer_id[:8]}...")
            for idx, (_, rec) in enumerate(recs.iterrows(), 1):
                print(f"  {idx}. {rec['product_id'][:8]}... (Score: {rec['ensemble_score']:.3f})")
                
                sample_recs_list.append({
                    'customer_id': customer_id,
                    'product_id': rec['product_id'],
                    'score': rec['ensemble_score'],
                    'rank': idx
                })
    
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

# ============================================================================
# STEP 5: SAVE FINAL RECOMMENDATIONS
# ============================================================================

print("\n" + "-" * 80)
print("STEP 5: SAVING FINAL RECOMMENDATIONS")
print("-" * 80)

try:
    # Save sample recommendations
    sample_recs_df = pd.DataFrame(sample_recs_list)
    sample_recs_path = DATA_DIR / "hybrid_sample_recommendations.csv"
    sample_recs_df.to_csv(sample_recs_path, index=False)
    print(f"✓ Saved sample recommendations: {sample_recs_path}")
    
    # Generate recommendations for top 200 customers
    print(f"\n⏳ Generating final recommendations for top 200 customers...")
    
    if cf_recommendations is not None:
        top_customers = cf_recommendations.groupby('customer_id').size().nlargest(200).index.tolist()
    else:
        top_customers = engine.customer_ids[:200]
    
    final_recs_list = []
    
    for customer_id in top_customers:
        recs = engine.get_hybrid_recommendations(customer_id, top_n=5)
        
        if recs is not None:
            for _, rec in recs.iterrows():
                final_recs_list.append({
                    'customer_id': customer_id,
                    'product_id': rec['product_id'],
                    'ensemble_score': rec['ensemble_score'],
                    'rank': len([r for r in final_recs_list if r['customer_id'] == customer_id]) + 1
                })
    
    final_recs_df = pd.DataFrame(final_recs_list)
    final_recs_path = DATA_DIR / "hybrid_recommendations_final.csv"
    final_recs_df.to_csv(final_recs_path, index=False)
    print(f"✓ Saved final recommendations: {final_recs_path}")
    print(f"  Total recommendations: {len(final_recs_df):,}")
    print(f"  Customers: {final_recs_df['customer_id'].nunique():,}")
    
    # Save engine summary
    summary = {
        'metric': [
            'Apriori Rules',
            'CF Customers',
            'CF Products',
            'Hybrid Recommendations',
            'Average Ensemble Score',
            'Fusion Strategy'
        ],
        'value': [
            len(apriori_rules) if apriori_rules is not None else 0,
            len(engine.customer_ids),
            len(engine.product_ids),
            len(final_recs_df),
            f"{final_recs_df['ensemble_score'].mean():.3f}",
            '60% CF + 40% Apriori'
        ]
    }
    summary_df = pd.DataFrame(summary)
    summary_path = DATA_DIR / "hybrid_engine_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"✓ Saved engine summary: {summary_path}")
    
except Exception as e:
    print(f"✗ Error saving: {e}")
    exit(1)

# ============================================================================
# STEP 6: FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 80)
print("✓ STEP 6 COMPLETE - HYBRID RECOMMENDATION ENGINE READY!")
print("=" * 80)

print(f"""
📊 RECOMMENDATION ENGINE SUMMARY:
  
  Components:
  • Apriori Association Rules: {len(apriori_rules) if apriori_rules is not None else 0:,} rules
  • Collaborative Filtering: {len(engine.customer_ids):,} customers × {len(engine.product_ids):,} products
  
  Output:
  • Total Recommendations: {len(final_recs_df):,}
  • Customers Covered: {final_recs_df['customer_id'].nunique():,}
  • Avg Ensemble Score: {final_recs_df['ensemble_score'].mean():.3f}
  
  Fusion Strategy:
  • 60% Collaborative Filtering (Personalized)
  • 40% Apriori Rules (Buying Patterns)
  
📁 OUTPUT FILES:
  • hybrid_recommendations_final.csv - Final recommendations (200 customers)
  • hybrid_sample_recommendations.csv - Sample recommendations (10 customers)
  • hybrid_engine_summary.csv - Engine statistics
  
✓ Recommendation engine fully operational!
✓ Ready for Step 7: Power BI Dashboard
""")