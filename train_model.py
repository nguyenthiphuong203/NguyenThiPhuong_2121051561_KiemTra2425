"""
Huấn luyện mô hình Random Forest dự đoán hành vi mua sắm IT
Công ty Trần Gia
"""

import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve, auc
)
from imblearn.over_sampling import SMOTE

import matplotlib.pyplot as plt
import seaborn as sns

from data_preprocessing import load_and_preprocess

import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Class huấn luyện và đánh giá mô hình
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.model = None
        self.best_params = None
        self.feature_importance = None
        self.metrics = {}
        
    def split_data(self, X, y, test_size=0.15, val_size=0.15):
        """
        Chia dữ liệu thành train, validation, test
        
        Parameters:
        -----------
        X : pd.DataFrame
            Features
        y : pd.Series
            Target
        test_size : float
            Tỷ lệ test set
        val_size : float
            Tỷ lệ validation set
            
        Returns:
        --------
        X_train, X_val, X_test, y_train, y_val, y_test
        """
        # Chia train+val và test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Chia train và val
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=self.random_state, stratify=y_temp
        )
        
        print("=== PHÂN CHIA DỮ LIỆU ===")
        print(f"Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
        print(f"Validation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(X)*100:.1f}%)")
        print(f"Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def apply_smote(self, X_train, y_train):
        """
        Áp dụng SMOTE để cân bằng dữ liệu
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training target
            
        Returns:
        --------
        X_resampled, y_resampled
        """
        print("\n=== ÁP DỤNG SMOTE ===")
        print(f"Trước SMOTE - Class 0: {(y_train==0).sum()}, Class 1: {(y_train==1).sum()}")
        
        smote = SMOTE(random_state=self.random_state)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        
        print(f"Sau SMOTE - Class 0: {(y_resampled==0).sum()}, Class 1: {(y_resampled==1).sum()}")
        
        return X_resampled, y_resampled
    
    def grid_search(self, X_train, y_train, quick=True):
        """
        Tìm kiếm siêu tham số tối ưu
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training target
        quick : bool
            Nếu True, dùng grid nhỏ hơn để test nhanh
            
        Returns:
        --------
        best_params : dict
            Tham số tối ưu
        """
        print("\n=== GRID SEARCH ===")
        
        if quick:
            # Grid nhỏ cho test nhanh
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [10, 15],
                'min_samples_split': [10, 20],
                'min_samples_leaf': [5, 10],
                'max_features': ['sqrt']
            }
            cv = 3
        else:
            # Grid đầy đủ như trong báo cáo
            param_grid = {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [10, 15, 20, 25, None],
                'min_samples_split': [2, 5, 10, 20],
                'min_samples_leaf': [1, 2, 5, 10],
                'max_features': ['sqrt', 'log2', 0.3, 0.5]
            }
            cv = 5
        
        rf = RandomForestClassifier(
            class_weight='balanced',
            random_state=self.random_state,
            n_jobs=-1
        )
        
        grid_search = GridSearchCV(
            rf, param_grid, cv=cv, scoring='f1', 
            verbose=1, n_jobs=-1
        )
        
        print(f"Đang thử nghiệm {len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf']) * len(param_grid['max_features'])} kết hợp...")
        
        grid_search.fit(X_train, y_train)
        
        self.best_params = grid_search.best_params_
        
        print(f"\n✓ Tham số tối ưu:")
        for param, value in self.best_params.items():
            print(f"  {param}: {value}")
        print(f"  Best F1-Score (CV): {grid_search.best_score_:.4f}")
        
        return self.best_params
    
    def train(self, X_train, y_train, params=None):
        """
        Huấn luyện mô hình
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training target
        params : dict
            Tham số mô hình (nếu None, dùng tham số mặc định tối ưu)
        """
        print("\n=== HUẤN LUYỆN MÔ HÌNH ===")
        
        if params is None:
            # Tham số tối ưu từ báo cáo
            params = {
                'n_estimators': 300,
                'max_depth': 15,
                'min_samples_split': 10,
                'min_samples_leaf': 5,
                'max_features': 'sqrt',
                'class_weight': 'balanced',
                'random_state': self.random_state,
                'n_jobs': -1
            }
        
        self.model = RandomForestClassifier(**params)
        
        print("Đang huấn luyện...")
        start_time = datetime.now()
        self.model.fit(X_train, y_train)
        training_time = (datetime.now() - start_time).total_seconds()
        
        print(f"✓ Hoàn thành huấn luyện trong {training_time:.1f} giây")
        
        # Tính feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
    def evaluate(self, X_test, y_test, dataset_name='Test'):
        """
        Đánh giá mô hình
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Test features
        y_test : pd.Series
            Test target
        dataset_name : str
            Tên dataset (để hiển thị)
            
        Returns:
        --------
        metrics : dict
            Các chỉ số đánh giá
        """
        print(f"\n=== ĐÁNH GIÁ MÔ HÌNH ({dataset_name}) ===")
        
        # Dự đoán
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Tính các metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        # Tính AUC-PR
        precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
        metrics['auc_pr'] = auc(recall_curve, precision_curve)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # In kết quả
        print(f"\nMa trận nhầm lẫn:")
        print(f"                 Dự đoán Không mua | Dự đoán Có mua")
        print(f"Thực tế Không mua:      {tn:4d}       |      {fp:4d}")
        print(f"Thực tế Có mua:         {fn:4d}       |      {tp:4d}")
        
        print(f"\nCác chỉ số đánh giá:")
        print(f"  Accuracy:  {metrics['accuracy']:.3f} ({metrics['accuracy']*100:.1f}%)")
        print(f"  Precision: {metrics['precision']:.3f} ({metrics['precision']*100:.1f}%)")
        print(f"  Recall:    {metrics['recall']:.3f} ({metrics['recall']*100:.1f}%)")
        print(f"  F1-Score:  {metrics['f1_score']:.3f} ({metrics['f1_score']*100:.1f}%)")
        print(f"  AUC-ROC:   {metrics['roc_auc']:.3f}")
        print(f"  AUC-PR:    {metrics['auc_pr']:.3f}")
        
        # Lưu metrics
        self.metrics[dataset_name] = metrics
        
        return metrics
    
    def plot_feature_importance(self, top_n=15, save_path='feature_importance.png'):
        """
        Vẽ biểu đồ feature importance
        
        Parameters:
        -----------
        top_n : int
            Số lượng features quan trọng nhất cần hiển thị
        save_path : str
            Đường dẫn lưu hình
        """
        plt.figure(figsize=(10, 8))
        
        top_features = self.feature_importance.head(top_n)
        
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance Score')
        plt.title(f'Top {top_n} Feature Importance')
        plt.gca().invert_yaxis()
        
        # Thêm giá trị
        for i, v in enumerate(top_features['importance']):
            plt.text(v, i, f' {v:.4f}', va='center')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Đã lưu biểu đồ feature importance: {save_path}")
        plt.close()
    
    def plot_roc_curve(self, X_test, y_test, save_path='roc_curve.png'):
        """
        Vẽ đường cong ROC
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Test features
        y_test : pd.Series
            Test target
        save_path : str
            Đường dẫn lưu hình
        """
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Đã lưu đường cong ROC: {save_path}")
        plt.close()
    
    def save_model(self, filepath='random_forest_model.pkl'):
        """
        Lưu mô hình
        
        Parameters:
        -----------
        filepath : str
            Đường dẫn lưu mô hình
        """
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"\n✓ Đã lưu mô hình: {filepath}")
    
    def save_results(self, filepath='training_results.json'):
        """
        Lưu kết quả huấn luyện
        
        Parameters:
        -----------
        filepath : str
            Đường dẫn lưu kết quả
        """
        results = {
            'best_params': self.best_params,
            'metrics': self.metrics,
            'feature_importance': self.feature_importance.head(15).to_dict('records'),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Đã lưu kết quả: {filepath}")


def main():
    """
    Hàm chính để huấn luyện mô hình
    """
    print("=" * 60)
    print("MÔ HÌNH DỰ ĐOÁN HÀNH VI MUA SẮM IT - CÔNG TY TRẦN GIA")
    print("=" * 60)
    
    # 1. Load và preprocess dữ liệu
    X, y, preprocessor = load_and_preprocess('customer_data.csv')
    
    # 2. Khởi tạo trainer
    trainer = ModelTrainer(random_state=42)
    
    # 3. Chia dữ liệu
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.split_data(X, y)
    
    # 4. Áp dụng SMOTE
    X_train_resampled, y_train_resampled = trainer.apply_smote(X_train, y_train)
    
    # 5. Grid search (tùy chọn - mất nhiều thời gian)
    # trainer.grid_search(X_train_resampled, y_train_resampled, quick=True)
    
    # 6. Huấn luyện mô hình
    trainer.train(X_train_resampled, y_train_resampled)
    
    # 7. Đánh giá trên validation set
    trainer.evaluate(X_val, y_val, dataset_name='Validation')
    
    # 8. Đánh giá trên test set
    trainer.evaluate(X_test, y_test, dataset_name='Test')
    
    # 9. Vẽ biểu đồ
    trainer.plot_feature_importance(top_n=15)
    trainer.plot_roc_curve(X_test, y_test)
    
    # 10. Lưu mô hình và kết quả
    trainer.save_model('random_forest_model.pkl')
    
    # Lưu preprocessor
    with open('preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)
    print("✓ Đã lưu preprocessor: preprocessor.pkl")
    
    trainer.save_results('training_results.json')
    
    # 11. In top features
    print("\n=== TOP 15 FEATURES QUAN TRỌNG NHẤT ===")
    for i, row in trainer.feature_importance.head(15).iterrows():
        print(f"{i+1:2d}. {row['feature']:30s} {row['importance']:.4f} ({row['importance']*100:.2f}%)")
    
    print("\n" + "=" * 60)
    print("✓ HOÀN THÀNH HUẤN LUYỆN MÔ HÌNH")
    print("=" * 60)


if __name__ == "__main__":
    main()
