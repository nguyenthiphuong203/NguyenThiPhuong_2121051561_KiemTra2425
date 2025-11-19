"""
Dự đoán hành vi mua sắm cho khách hàng mới
Công ty Trần Gia
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')


class PurchasePrediction:
    """
    Class dự đoán hành vi mua sắm
    """
    
    def __init__(self, model_path='random_forest_model.pkl', 
                 preprocessor_path='preprocessor.pkl'):
        """
        Khởi tạo predictor
        
        Parameters:
        -----------
        model_path : str
            Đường dẫn file mô hình
        preprocessor_path : str
            Đường dẫn file preprocessor
        """
        # Load model
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        print(f"✓ Đã load mô hình: {model_path}")
        
        # Load preprocessor
        with open(preprocessor_path, 'rb') as f:
            self.preprocessor = pickle.load(f)
        print(f"✓ Đã load preprocessor: {preprocessor_path}")
    
    def predict_single(self, customer_data):
        """
        Dự đoán cho một khách hàng
        
        Parameters:
        -----------
        customer_data : dict
            Thông tin khách hàng
            
        Returns:
        --------
        result : dict
            Kết quả dự đoán
        """
        # Chuyển sang DataFrame
        df = pd.DataFrame([customer_data])
        
        # Preprocess
        X, _ = self.preprocessor.prepare_features(df, fit=False)
        
        # Dự đoán
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0]
        
        # Lấy feature importance cho khách hàng này
        feature_contributions = self._get_feature_contributions(X)
        
        result = {
            'customer_id': customer_data.get('customer_id', 'Unknown'),
            'prediction': int(prediction),
            'prediction_label': 'Sẽ mua' if prediction == 1 else 'Không mua',
            'probability_not_purchase': float(probability[0]),
            'probability_purchase': float(probability[1]),
            'confidence': float(max(probability)),
            'top_factors': feature_contributions[:5]
        }
        
        return result
    
    def predict_batch(self, customers_df):
        """
        Dự đoán cho nhiều khách hàng
        
        Parameters:
        -----------
        customers_df : pd.DataFrame
            DataFrame chứa thông tin khách hàng
            
        Returns:
        --------
        results_df : pd.DataFrame
            DataFrame chứa kết quả dự đoán
        """
        # Lưu customer_id
        customer_ids = customers_df['customer_id'].values if 'customer_id' in customers_df.columns else None
        
        # Preprocess
        X, _ = self.preprocessor.prepare_features(customers_df, fit=False)
        
        # Dự đoán
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # Tạo DataFrame kết quả
        results_df = pd.DataFrame({
            'customer_id': customer_ids if customer_ids is not None else range(len(predictions)),
            'prediction': predictions,
            'prediction_label': ['Sẽ mua' if p == 1 else 'Không mua' for p in predictions],
            'probability_not_purchase': probabilities[:, 0],
            'probability_purchase': probabilities[:, 1],
            'confidence': np.max(probabilities, axis=1)
        })
        
        return results_df
    
    def _get_feature_contributions(self, X):
        """
        Lấy các yếu tố đóng góp vào dự đoán
        
        Parameters:
        -----------
        X : pd.DataFrame
            Features của khách hàng
            
        Returns:
        --------
        contributions : list
            Danh sách các yếu tố quan trọng
        """
        # Lấy feature importance từ model
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.model.feature_importances_,
            'value': X.iloc[0].values
        })
        
        # Tính contribution score (importance * normalized value)
        # Normalize value về [0, 1]
        for idx, row in feature_importance.iterrows():
            if row['value'] != 0:
                # Simple normalization (có thể cải thiện)
                feature_importance.loc[idx, 'contribution'] = row['importance'] * min(abs(row['value']) / 10, 1)
            else:
                feature_importance.loc[idx, 'contribution'] = 0
        
        # Sắp xếp theo contribution
        feature_importance = feature_importance.sort_values('contribution', ascending=False)
        
        # Lấy top features
        contributions = []
        for _, row in feature_importance.head(10).iterrows():
            contributions.append({
                'feature': row['feature'],
                'value': float(row['value']),
                'importance': float(row['importance']),
                'contribution': float(row['contribution'])
            })
        
        return contributions
    
    def get_recommendation(self, result):
        """
        Đưa ra khuyến nghị dựa trên kết quả dự đoán
        
        Parameters:
        -----------
        result : dict
            Kết quả dự đoán
            
        Returns:
        --------
        recommendation : dict
            Khuyến nghị hành động
        """
        prob = result['probability_purchase']
        
        if prob >= 0.7:
            priority = 'Cao'
            action = 'Liên hệ ngay lập tức, ưu tiên gặp trực tiếp, chuẩn bị proposal chi tiết'
            expected_conversion = 'Rất cao (>70%)'
        elif prob >= 0.5:
            priority = 'Trung bình - Cao'
            action = 'Liên hệ trong vòng 2-3 ngày, gửi thông tin sản phẩm chi tiết, đề xuất demo'
            expected_conversion = 'Cao (50-70%)'
        elif prob >= 0.3:
            priority = 'Trung bình'
            action = 'Theo dõi định kỳ, gửi email marketing, nurture lead'
            expected_conversion = 'Trung bình (30-50%)'
        else:
            priority = 'Thấp'
            action = 'Thêm vào danh sách email marketing, theo dõi hành vi website'
            expected_conversion = 'Thấp (<30%)'
        
        recommendation = {
            'priority': priority,
            'action': action,
            'expected_conversion': expected_conversion,
            'suggested_timeline': '1-2 ngày' if prob >= 0.7 else '3-7 ngày' if prob >= 0.5 else '1-2 tuần'
        }
        
        return recommendation
    
    def print_prediction_report(self, result):
        """
        In báo cáo dự đoán chi tiết
        
        Parameters:
        -----------
        result : dict
            Kết quả dự đoán
        """
        print("\n" + "=" * 60)
        print("BÁO CÁO DỰ ĐOÁN HÀNH VI MUA SẮM")
        print("=" * 60)
        
        print(f"\nKhách hàng: {result['customer_id']}")
        print(f"\nKẾT QUẢ DỰ ĐOÁN:")
        print(f"  Dự đoán: {result['prediction_label']}")
        print(f"  Xác suất mua hàng: {result['probability_purchase']*100:.1f}%")
        print(f"  Xác suất không mua: {result['probability_not_purchase']*100:.1f}%")
        print(f"  Độ tin cậy: {result['confidence']*100:.1f}%")
        
        print(f"\nTOP 5 YẾU TỐ ẢNH HƯỞNG:")
        for i, factor in enumerate(result['top_factors'], 1):
            print(f"  {i}. {factor['feature']:30s} (giá trị: {factor['value']:.2f}, importance: {factor['importance']:.4f})")
        
        # Khuyến nghị
        recommendation = self.get_recommendation(result)
        print(f"\nKHUYẾN NGHỊ:")
        print(f"  Mức độ ưu tiên: {recommendation['priority']}")
        print(f"  Hành động: {recommendation['action']}")
        print(f"  Tỷ lệ chuyển đổi dự kiến: {recommendation['expected_conversion']}")
        print(f"  Thời gian đề xuất: {recommendation['suggested_timeline']}")
        
        print("\n" + "=" * 60)


def example_single_prediction():
    """
    Ví dụ dự đoán cho một khách hàng
    """
    print("\n=== VÍ DỤ: DỰ ĐOÁN CHO MỘT KHÁCH HÀNG ===\n")
    
    # Khởi tạo predictor
    predictor = PurchasePrediction()
    
    # Thông tin khách hàng mẫu (khách hàng tiềm năng cao)
    customer_high_potential = {
        'customer_id': 'CUST_DEMO_001',
        'company_size': 'Medium',
        'industry': 'Finance',
        'company_age': 8,
        'annual_revenue': 25000,
        'it_budget': 2000,
        'current_it_infrastructure': 3,
        'total_interactions': 18,
        'email_opens': 12,
        'email_clicks': 8,
        'phone_calls': 5,
        'meetings': 3,
        'demo_requests': 2,
        'quote_requests': 3,
        'days_since_last_contact': 5,
        'website_visits': 15,
        'pages_per_visit': 8.5,
        'avg_session_duration': 320,
        'product_page_views': 10,
        'pricing_page_views': 6,
        'previous_purchases': 2,
        'total_spent': 450,
        'avg_order_value': 225,
        'months_since_last_purchase': 6
    }
    
    # Dự đoán
    result = predictor.predict_single(customer_high_potential)
    predictor.print_prediction_report(result)
    
    # Khách hàng tiềm năng thấp
    print("\n\n=== KHÁCH HÀNG TIỀM NĂNG THẤP ===\n")
    
    customer_low_potential = {
        'customer_id': 'CUST_DEMO_002',
        'company_size': 'Micro',
        'industry': 'Other',
        'company_age': 2,
        'annual_revenue': 1500,
        'it_budget': 50,
        'current_it_infrastructure': 2,
        'total_interactions': 3,
        'email_opens': 2,
        'email_clicks': 0,
        'phone_calls': 1,
        'meetings': 0,
        'demo_requests': 0,
        'quote_requests': 0,
        'days_since_last_contact': 45,
        'website_visits': 2,
        'pages_per_visit': 3.0,
        'avg_session_duration': 90,
        'product_page_views': 1,
        'pricing_page_views': 0,
        'previous_purchases': 0,
        'total_spent': 0,
        'avg_order_value': 0,
        'months_since_last_purchase': np.nan
    }
    
    result = predictor.predict_single(customer_low_potential)
    predictor.print_prediction_report(result)


def example_batch_prediction():
    """
    Ví dụ dự đoán cho nhiều khách hàng
    """
    print("\n\n=== VÍ DỤ: DỰ ĐOÁN HÀNG LOẠT ===\n")
    
    # Khởi tạo predictor
    predictor = PurchasePrediction()
    
    # Load dữ liệu mẫu
    try:
        df = pd.read_csv('sample_data.csv')
        print(f"Đã load {len(df)} khách hàng từ sample_data.csv")
    except:
        print("Không tìm thấy sample_data.csv, sử dụng customer_data.csv")
        df = pd.read_csv('customer_data.csv').sample(n=20, random_state=42)
    
    # Loại bỏ cột target nếu có
    if 'purchased' in df.columns:
        actual = df['purchased']
        df = df.drop('purchased', axis=1)
    else:
        actual = None
    
    # Dự đoán
    results = predictor.predict_batch(df)
    
    # Hiển thị kết quả
    print("\nKẾT QUẢ DỰ ĐOÁN:")
    print(results[['customer_id', 'prediction_label', 'probability_purchase', 'confidence']].head(10))
    
    # Phân loại theo mức độ ưu tiên
    results['priority'] = pd.cut(
        results['probability_purchase'],
        bins=[0, 0.3, 0.5, 0.7, 1.0],
        labels=['Thấp', 'Trung bình', 'Cao', 'Rất cao']
    )
    
    print("\nPHÂN LOẠI THEO MỨC ĐỘ ƯU TIÊN:")
    print(results['priority'].value_counts().sort_index())
    
    # Top 10 khách hàng tiềm năng nhất
    print("\nTOP 10 KHÁCH HÀNG TIỀM NĂNG NHẤT:")
    top_customers = results.nlargest(10, 'probability_purchase')
    print(top_customers[['customer_id', 'probability_purchase', 'priority']])
    
    # Nếu có actual, tính accuracy
    if actual is not None:
        results['actual'] = actual.values
        accuracy = (results['prediction'] == results['actual']).mean()
        print(f"\nĐộ chính xác trên mẫu này: {accuracy*100:.1f}%")
    
    # Lưu kết quả
    results.to_csv('prediction_results.csv', index=False, encoding='utf-8-sig')
    print("\n✓ Đã lưu kết quả dự đoán: prediction_results.csv")


if __name__ == "__main__":
    # Chạy ví dụ
    example_single_prediction()
    example_batch_prediction()
