"""
Tiền xử lý dữ liệu cho mô hình dự đoán hành vi mua sắm IT
Công ty Trần Gia
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Class xử lý tiền xử lý dữ liệu
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.imputers = {}
        self.feature_names = None
        
    def handle_missing_values(self, df):
        """
        Xử lý giá trị thiếu
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame cần xử lý
            
        Returns:
        --------
        pd.DataFrame
            DataFrame đã xử lý missing values
        """
        df = df.copy()
        
        # Biến liên tục: điền bằng median theo nhóm
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                # Điền bằng median của nhóm company_size và industry
                if col not in ['previous_purchases', 'total_spent', 'avg_order_value', 'months_since_last_purchase']:
                    df[col] = df.groupby(['company_size', 'industry'])[col].transform(
                        lambda x: x.fillna(x.median())
                    )
                    # Nếu vẫn còn NaN (nhóm không có giá trị), điền bằng median toàn bộ
                    df[col].fillna(df[col].median(), inplace=True)
                else:
                    # Biến lịch sử mua hàng: NaN = 0
                    df[col].fillna(0, inplace=True)
        
        return df
    
    def handle_outliers(self, df, columns=None):
        """
        Xử lý outliers bằng phương pháp winsorization
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame cần xử lý
        columns : list
            Danh sách cột cần xử lý outliers
            
        Returns:
        --------
        pd.DataFrame
            DataFrame đã xử lý outliers
        """
        df = df.copy()
        
        if columns is None:
            columns = ['annual_revenue', 'it_budget', 'total_interactions', 
                      'website_visits', 'total_spent']
        
        for col in columns:
            if col in df.columns:
                # Winsorize tại percentile 1% và 99%
                lower = df[col].quantile(0.01)
                upper = df[col].quantile(0.99)
                df[col] = df[col].clip(lower=lower, upper=upper)
        
        return df
    
    def encode_categorical(self, df, fit=True):
        """
        Mã hóa biến phân loại
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame cần mã hóa
        fit : bool
            Nếu True, fit encoder mới. Nếu False, dùng encoder đã fit
            
        Returns:
        --------
        pd.DataFrame
            DataFrame đã mã hóa
        """
        df = df.copy()
        
        # Label Encoding cho biến thứ tự
        ordinal_cols = {
            'company_size': ['Micro', 'Small', 'Medium', 'Large'],
            'current_it_infrastructure': [1, 2, 3, 4, 5]
        }
        
        for col, order in ordinal_cols.items():
            if col in df.columns:
                if fit:
                    le = LabelEncoder()
                    le.fit(order)
                    self.label_encoders[col] = le
                df[col] = self.label_encoders[col].transform(df[col])
        
        # One-Hot Encoding cho biến danh nghĩa
        if 'industry' in df.columns:
            df = pd.get_dummies(df, columns=['industry'], prefix='industry', drop_first=False)
        
        return df
    
    def create_features(self, df):
        """
        Tạo các biến mới (Feature Engineering)
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame gốc
            
        Returns:
        --------
        pd.DataFrame
            DataFrame với các biến mới
        """
        df = df.copy()
        
        # 1. Engagement Score
        df['engagement_score'] = (
            df['email_opens'] * 0.1 +
            df['email_clicks'] * 0.3 +
            df['phone_calls'] * 0.5 +
            df['meetings'] * 1.0 +
            df['demo_requests'] * 2.0 +
            df['quote_requests'] * 3.0
        )
        
        # 2. IT Budget Ratio
        df['it_budget_ratio'] = (df['it_budget'] / df['annual_revenue'] * 100).round(2)
        
        # 3. Purchase Recency Score
        df['purchase_recency_score'] = np.where(
            df['months_since_last_purchase'].notna(),
            1 / (1 + df['months_since_last_purchase']),
            0
        )
        
        # 4. Website Engagement
        df['website_engagement'] = (
            df['website_visits'] * 
            df['pages_per_visit'] * 
            np.log1p(df['avg_session_duration'])
        ).round(2)
        
        # 5. Customer Lifetime Value Proxy
        df['clv_proxy'] = (df['previous_purchases'] * df['avg_order_value']).round(0)
        
        # 6. High Intent Score (tổng hợp các tín hiệu mạnh)
        df['high_intent_score'] = (
            df['quote_requests'] * 3 +
            df['demo_requests'] * 2 +
            df['pricing_page_views'] * 1
        )
        
        # 7. Interaction Intensity (tương tác trên ngày)
        df['interaction_intensity'] = (
            df['total_interactions'] / (df['days_since_last_contact'] + 1)
        ).round(3)
        
        # 8. Is Returning Customer
        df['is_returning_customer'] = (df['previous_purchases'] > 0).astype(int)
        
        return df
    
    def prepare_features(self, df, target_col='purchased', fit=True):
        """
        Chuẩn bị features cho mô hình
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame gốc
        target_col : str
            Tên cột target
        fit : bool
            Nếu True, fit preprocessor. Nếu False, transform với preprocessor đã fit
            
        Returns:
        --------
        X : pd.DataFrame
            Features
        y : pd.Series
            Target (nếu có)
        """
        df = df.copy()
        
        # Loại bỏ customer_id
        if 'customer_id' in df.columns:
            df = df.drop('customer_id', axis=1)
        
        # Xử lý missing values
        df = self.handle_missing_values(df)
        
        # Xử lý outliers
        df = self.handle_outliers(df)
        
        # Tạo features mới
        df = self.create_features(df)
        
        # Mã hóa categorical
        df = self.encode_categorical(df, fit=fit)
        
        # Tách X và y
        if target_col in df.columns:
            y = df[target_col]
            X = df.drop(target_col, axis=1)
        else:
            y = None
            X = df
        
        # Lưu feature names
        if fit:
            self.feature_names = X.columns.tolist()
        
        # Đảm bảo thứ tự cột đúng khi transform
        if not fit and self.feature_names is not None:
            # Thêm các cột thiếu với giá trị 0
            for col in self.feature_names:
                if col not in X.columns:
                    X[col] = 0
            # Sắp xếp lại cột
            X = X[self.feature_names]
        
        return X, y
    
    def get_feature_info(self, X):
        """
        In thông tin về features
        
        Parameters:
        -----------
        X : pd.DataFrame
            DataFrame features
        """
        print("=== THÔNG TIN FEATURES ===")
        print(f"Số lượng features: {X.shape[1]}")
        print(f"Số lượng samples: {X.shape[0]}")
        print(f"\nDanh sách features:")
        for i, col in enumerate(X.columns, 1):
            print(f"{i:2d}. {col}")
        
        print(f"\nThống kê mô tả:")
        print(X.describe().T[['mean', 'std', 'min', 'max']])


def load_and_preprocess(filepath, preprocessor=None):
    """
    Load và preprocess dữ liệu
    
    Parameters:
    -----------
    filepath : str
        Đường dẫn file dữ liệu
    preprocessor : DataPreprocessor
        Preprocessor đã fit (nếu có)
        
    Returns:
    --------
    X : pd.DataFrame
        Features
    y : pd.Series
        Target
    preprocessor : DataPreprocessor
        Preprocessor đã fit
    """
    # Load data
    print(f"Đang load dữ liệu từ {filepath}...")
    df = pd.read_csv(filepath)
    print(f"✓ Đã load {len(df)} records")
    
    # Preprocess
    if preprocessor is None:
        preprocessor = DataPreprocessor()
        fit = True
    else:
        fit = False
    
    print("\nĐang tiền xử lý dữ liệu...")
    X, y = preprocessor.prepare_features(df, fit=fit)
    print("✓ Hoàn thành tiền xử lý")
    
    # In thông tin
    preprocessor.get_feature_info(X)
    
    if y is not None:
        print(f"\n=== PHÂN BỐ TARGET ===")
        print(f"Không mua (0): {(y==0).sum()} ({(y==0).mean()*100:.1f}%)")
        print(f"Có mua (1): {(y==1).sum()} ({(y==1).mean()*100:.1f}%)")
        print(f"Imbalance ratio: {(y==0).sum() / (y==1).sum():.2f}:1")
    
    return X, y, preprocessor


if __name__ == "__main__":
    # Test preprocessing
    X, y, preprocessor = load_and_preprocess('customer_data.csv')
    
    print("\n✓ Test preprocessing thành công!")
    print(f"Shape: X={X.shape}, y={y.shape}")
