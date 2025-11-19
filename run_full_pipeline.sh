#!/bin/bash

echo "=========================================="
echo "MÔ HÌNH DỰ ĐOÁN HÀNH VI MUA SẮM IT"
echo "Công ty Trần Gia"
echo "=========================================="
echo ""

# Kiểm tra Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 chưa được cài đặt"
    exit 1
fi

echo "✓ Python version: $(python3 --version)"
echo ""

# Cài đặt dependencies
echo "Bước 1: Cài đặt dependencies..."
pip install -q -r requirements.txt
if [ $? -eq 0 ]; then
    echo "✓ Đã cài đặt dependencies"
else
    echo "❌ Lỗi khi cài đặt dependencies"
    exit 1
fi
echo ""

# Tạo dữ liệu mẫu
echo "Bước 2: Tạo dữ liệu mẫu..."
python3 generate_sample_data.py
if [ $? -eq 0 ]; then
    echo "✓ Đã tạo dữ liệu mẫu"
else
    echo "❌ Lỗi khi tạo dữ liệu"
    exit 1
fi
echo ""

# Huấn luyện mô hình
echo "Bước 3: Huấn luyện mô hình..."
python3 train_model.py
if [ $? -eq 0 ]; then
    echo "✓ Đã huấn luyện mô hình"
else
    echo "❌ Lỗi khi huấn luyện mô hình"
    exit 1
fi
echo ""

# Chạy dự đoán demo
echo "Bước 4: Chạy dự đoán demo..."
python3 predict.py
if [ $? -eq 0 ]; then
    echo "✓ Đã chạy dự đoán demo"
else
    echo "❌ Lỗi khi chạy dự đoán"
    exit 1
fi
echo ""

echo "=========================================="
echo "✓ HOÀN THÀNH TOÀN BỘ QUY TRÌNH"
echo "=========================================="
echo ""
echo "Các file đã tạo:"
echo "  - customer_data.csv: Dữ liệu đầy đủ (2,847 khách hàng)"
echo "  - sample_data.csv: Dữ liệu mẫu (100 khách hàng)"
echo "  - random_forest_model.pkl: Mô hình đã huấn luyện"
echo "  - preprocessor.pkl: Preprocessor"
echo "  - training_results.json: Kết quả huấn luyện"
echo "  - feature_importance.png: Biểu đồ feature importance"
echo "  - roc_curve.png: Đường cong ROC"
echo "  - prediction_results.csv: Kết quả dự đoán demo"
echo ""
echo "Xem báo cáo đầy đủ tại: bao_cao_thuc_tap.md"
echo ""
