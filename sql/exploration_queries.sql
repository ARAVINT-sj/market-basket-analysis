-- ============================================
-- STEP 3: DATA EXPLORATION QUERIES
-- ============================================

-- QUERY 1: Table Structure and Row Counts
-- PURPOSE: Understand what data we have
SELECT 
    'customers' as table_name,
    COUNT(*) as row_count
FROM customers
UNION ALL
SELECT 'products', COUNT(*) FROM products
UNION ALL
SELECT 'orders', COUNT(*) FROM orders
UNION ALL
SELECT 'order_items', COUNT(*) FROM order_items;

-- QUERY 2: Customers Table Overview
SELECT 
    COUNT(DISTINCT customer_id) as unique_customers,
    COUNT(DISTINCT customer_unique_id) as unique_customer_persons,
    COUNT(DISTINCT customer_state) as states,
    COUNT(DISTINCT customer_city) as cities
FROM customers;

-- QUERY 3: Products Overview
SELECT 
    COUNT(DISTINCT product_id) as unique_products,
    COUNT(DISTINCT product_category_name) as categories,
    MIN(product_weight_g) as min_weight,
    MAX(product_weight_g) as max_weight,
    COUNT(*) as total_product_records
FROM products;

-- QUERY 4: Orders Timeline
SELECT 
    MIN(order_purchase_timestamp) as earliest_order,
    MAX(order_purchase_timestamp) as latest_order,
    COUNT(DISTINCT DATE(order_purchase_timestamp)) as total_days_with_orders
FROM orders;

-- QUERY 5: Order Status Distribution
SELECT 
    order_status,
    COUNT(*) as count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM orders), 2) as percentage
FROM orders
GROUP BY order_status
ORDER BY count DESC;

-- QUERY 6: Average Items per Order
SELECT 
    ROUND(COUNT(*) * 1.0 / COUNT(DISTINCT order_id), 2) as avg_items_per_order,
    MIN(items_per_order) as min_items,
    MAX(items_per_order) as max_items
FROM (
    SELECT 
        order_id,
        COUNT(*) as items_per_order
    FROM order_items
    GROUP BY order_id
);

-- QUERY 7: Price Statistics
SELECT 
    ROUND(MIN(price), 2) as min_price,
    ROUND(AVG(price), 2) as avg_price,
    ROUND(MAX(price), 2) as max_price,
    ROUND(COUNT(*), 0) as total_items
FROM order_items;

-- QUERY 8: Top 10 Product Categories
SELECT 
    p.product_category_name,
    COUNT(oi.order_item_id) as purchase_count,
    COUNT(DISTINCT oi.order_id) as unique_orders,
    ROUND(AVG(oi.price), 2) as avg_price
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
GROUP BY p.product_category_name
ORDER BY purchase_count DESC
LIMIT 10;

-- QUERY 9: Customer Purchase Frequency
SELECT 
    purchase_frequency,
    COUNT(DISTINCT customer_id) as number_of_customers,
    ROUND(COUNT(DISTINCT customer_id) * 100.0 / (SELECT COUNT(DISTINCT customer_id) FROM orders), 2) as percentage
FROM (
    SELECT 
        customer_id,
        COUNT(DISTINCT order_id) as purchase_frequency
    FROM orders
    GROUP BY customer_id
)
GROUP BY purchase_frequency
ORDER BY purchase_frequency;

-- QUERY 10: Geographic Distribution (Top 10 States)
SELECT 
    customer_state,
    COUNT(DISTINCT customer_id) as customers,
    COUNT(DISTINCT o.order_id) as orders,
    ROUND(SUM(oi.price), 2) as total_revenue
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
JOIN order_items oi ON o.order_id = oi.order_id
GROUP BY customer_state
ORDER BY total_revenue DESC
LIMIT 10;

-- QUERY 11: Sample Data from Each Table
-- CUSTOMERS
SELECT 'CUSTOMERS TABLE - Sample Data' as section;
SELECT * FROM customers LIMIT 3;

-- PRODUCTS
SELECT 'PRODUCTS TABLE - Sample Data' as section;
SELECT * FROM products LIMIT 3;

-- ORDERS
SELECT 'ORDERS TABLE - Sample Data' as section;
SELECT * FROM orders LIMIT 3;

-- ORDER_ITEMS
SELECT 'ORDER_ITEMS TABLE - Sample Data' as section;
SELECT * FROM order_items LIMIT 3;

-- QUERY 12: Data Quality Check - Missing Values
SELECT 
    'customers' as table_name,
    SUM(CASE WHEN customer_id IS NULL THEN 1 ELSE 0 END) as null_customer_id,
    SUM(CASE WHEN customer_city IS NULL THEN 1 ELSE 0 END) as null_city,
    SUM(CASE WHEN customer_state IS NULL THEN 1 ELSE 0 END) as null_state
FROM customers
UNION ALL
SELECT 
    'products',
    SUM(CASE WHEN product_id IS NULL THEN 1 ELSE 0 END),
    SUM(CASE WHEN product_category_name IS NULL THEN 1 ELSE 0 END),
    SUM(CASE WHEN product_weight_g IS NULL THEN 1 ELSE 0 END)
FROM products
UNION ALL
SELECT 
    'orders',
    SUM(CASE WHEN order_id IS NULL THEN 1 ELSE 0 END),
    SUM(CASE WHEN customer_id IS NULL THEN 1 ELSE 0 END),
    SUM(CASE WHEN order_status IS NULL THEN 1 ELSE 0 END)
FROM orders
UNION ALL
SELECT 
    'order_items',
    SUM(CASE WHEN order_id IS NULL THEN 1 ELSE 0 END),
    SUM(CASE WHEN product_id IS NULL THEN 1 ELSE 0 END),
    SUM(CASE WHEN price IS NULL THEN 1 ELSE 0 END)
FROM order_items;