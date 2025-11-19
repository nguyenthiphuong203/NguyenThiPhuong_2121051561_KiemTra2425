"""
Tạo dữ liệu mẫu cho mô hình dự đoán hành vi mua sắm IT
Công ty Trần Gia
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set random seed để tái tạo được kết quả
np.random.seed(42)

def generate_customer_data(n_samples=2847):
    """
    Tạo dữ liệu mẫu cho khách hàng doanh nghiệp
    
    Parameters:
    -----------
    n_samples : int
        Số lượng khách hàng cần tạo
    
    Returns:
    --------
    pd.DataFrame
        DataFrame chứa dữ liệu khách hàng
    """
    
    # Định nghĩa các categories
    company_sizes = ['Micro', 'Small', 'Medium', 'Large']
    company_size_weights = [0.35, 0.40, 0.18, 0.07]  # Phân phối thực tế
    
    industries = ['Manufacturing', 'Retail', 'Services', 'Finance', 
                  'Education', 'Healthcare', 'Other']
    industry_weights = [0.25, 0.18, 0.20, 0.15, 0.10, 0.08, 0.04]
    
    # Tạo customer IDs
    customer_ids = [f'CUST{str(i).zfill(5)}' for i in range(1, n_samples + 1)]
    
    # Tạo dữ liệu cơ bản
    data = {
        'customer_id': customer_ids,
        'company_size': np.random.choice(company_sizes, n_samples, p=company_size_weights),
        'industry': np.random.choice(industries, n_samples, p=industry_weights),
        'company_age': np.random.gamma(shape=2, scale=4, size=n_samples).astype(int) + 1,
    }
    
    df = pd.DataFrame(data)
    
    # Tạo annual_revenue dựa trên company_size
    revenue_mapping = {
        'Micro': (500, 5000),
        'Small': (5000, 20000),
        'Medium': (20000, 80000),
        'Large': (80000, 200000)
    }
    
    df['annual_revenue'] = df['company_size'].apply(
        lambda x: np.random.uniform(*revenue_mapping[x])
    ).astype(int)
    
    # Tạo IT budget (2-10% của revenue, tùy ngành)
    industry_it_ratio = {
        'Finance': (0.06, 0.10),
        'Healthcare': (0.05, 0.08),
        'Manufacturing': (0.03, 0.06),
        'Retail': (0.04, 0.07),
        'Services': (0.04, 0.08),
        'Education': (0.02, 0.05),
        'Other': (0.03, 0.06)
    }
    
    df['it_budget'] = df.apply(
        lambda row: row['annual_revenue'] * np.random.uniform(
            *industry_it_ratio[row['industry']]
        ), axis=1
    ).astype(int)
    
    # Current IT infrastructure (1-5 scale)
    df['current_it_infrastructure'] = np.random.choice(
        [1, 2, 3, 4, 5], 
        n_samples, 
        p=[0.10, 0.25, 0.35, 0.20, 0.10]
    )
    
    # Lịch sử tương tác
    df['total_interactions'] = np.random.poisson(lam=12, size=n_samples) + 1
    df['email_opens'] = (df['total_interactions'] * np.random.uniform(0.3, 0.8, n_samples)).astype(int)
    df['email_clicks'] = (df['email_opens'] * np.random.uniform(0.1, 0.4, n_samples)).astype(int)
    df['phone_calls'] = np.random.poisson(lam=3, size=n_samples)
    df['meetings'] = np.random.poisson(lam=1.5, size=n_samples)
    df['demo_requests'] = np.random.poisson(lam=0.5, size=n_samples)
    df['quote_requests'] = np.random.poisson(lam=0.8, size=n_samples)
    df['days_since_last_contact'] = np.random.exponential(scale=20, size=n_samples).astype(int)
    
    # Hành vi website
    df['website_visits'] = np.random.poisson(lam=6, size=n_samples)
    df['pages_per_visit'] = np.random.uniform(2, 12, n_samples).round(1)
    df['avg_session_duration'] = np.random.exponential(scale=180, size=n_samples).astype(int) + 30
    df['product_page_views'] = (df['website_visits'] * np.random.uniform(0.2, 0.6, n_samples)).astype(int)
    df['pricing_page_views'] = (df['website_visits'] * np.random.uniform(0.1, 0.4, n_samples)).astype(int)
    
    # Lịch sử mua hàng (30% có lịch sử)
    has_history = np.random.random(n_samples) < 0.30
    df['previous_purchases'] = np.where(
        has_history,
        np.random.poisson(lam=2, size=n_samples) + 1,
        0
    )
    
    df['total_spent'] = np.where(
        df['previous_purchases'] > 0,
        df['previous_purchases'] * np.random.uniform(50, 500, n_samples),
        0
    ).astype(int)
    
    df['avg_order_value'] = np.where(
        df['previous_purchases'] > 0,
        df['total_spent'] / df['previous_purchases'],
        0
    ).round(0)
    
    df['months_since_last_purchase'] = np.where(
        df['previous_purchases'] > 0,
        np.random.exponential(scale=8, size=n_samples).astype(int) + 1,
        np.nan
    )
    
    # Tạo biến mục tiêu (purchased) dựa trên logic nghiệp vụ
    # Các yếu tố ảnh hưởng: quote_requests, demo_requests, it_budget, engagement
    
    # Tính engagement score
    engagement_score = (
        df['email_opens'] * 0.1 +
        df['email_clicks'] * 0.3 +
        df['phone_calls'] * 0.5 +
        df['meetings'] * 1.0 +
        df['demo_requests'] * 2.0 +
        df['quote_requests'] * 3.0
    )
    
    # Tính xác suất mua hàng (logistic function)
    logit = (
        -3.5 +  # Intercept
        0.15 * engagement_score +
        0.8 * df['quote_requests'] +
        0.5 * df['demo_requests'] +
        0.0003 * df['it_budget'] +
        0.3 * df['previous_purchases'] +
        -0.02 * df['days_since_last_contact'] +
        0.1 * df['pricing_page_views']
    )
    
    # Thêm noise
    logit += np.random.normal(0, 1, n_samples)
    
    # Convert to probability
    prob = 1 / (1 + np.exp(-logit))
    
    # Generate binary outcome
    df['purchased'] = (np.random.random(n_samples) < prob).astype(int)
    
    # Thêm một số missing values (8.4%)
    missing_mask = np.random.random(n_samples) < 0.084
    missing_cols = ['it_budget', 'current_it_infrastructure', 'avg_session_duration']
    
    for col in missing_cols:
        mask = np.random.random(n_samples) < 0.03
        df.loc[mask, col] = np.nan
    
    return df


def save_data(df, filename='customer_data.csv'):
    """Lưu dữ liệu ra file CSV"""
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"✓ Đã lưu {len(df)} khách hàng vào file: {filename}")
    
    # In thống kê
    print(f"\n=== THỐNG KÊ DỮ LIỆU ===")
    print(f"Tổng số khách hàng: {len(df)}")
    print(f"Số khách hàng mua hàng: {df['purchased'].sum()} ({df['purchased'].mean()*100:.1f}%)")
    print(f"Số khách hàng không mua: {(1-df['purchased']).sum()} ({(1-df['purchased'].mean())*100:.1f}%)")
    print(f"\nPhân bố theo quy mô:")
    print(df['company_size'].value_counts())
    print(f"\nPhân bố theo ngành:")
    print(df['industry'].value_counts())
    print(f"\nSố giá trị thiếu:")
    print(df.isnull().sum()[df.isnull().sum() > 0])


if __name__ == "__main__":
    print("Đang tạo dữ liệu mẫu...")
    df = generate_customer_data(n_samples=2847)
    save_data(df, 'customer_data.csv')
    
    # Tạo sample nhỏ cho demo
    sample_df = df.sample(n=100, random_state=42)
    save_data(sample_df, 'sample_data.csv')
    
    print("\n✓ Hoàn thành!")
