# ShopSmart E-Commerce Revenue Prediction

A machine learning notebook using `scikit-learn`'s `DecisionTreeClassifier` on `shop_smart_ecommerce.csv` to predict whether an online shopping session ends in a purchase (`Revenue`), addressing class imbalance and tuning tree depth/leaf constraints for F1-score[cite: 9].

## Dataset
- **File:** `shop_smart_ecommerce.csv` (12,330 rows, 18 columns, 0 missing values)[cite: 9]
- **Target:** `Revenue` (imbalanced binary: `False` = 10,422 / 84.53%, `True` = 1,908 / 15.47%, encoded as `0` and `1`)[cite: 9]
- **Features (17):** Session engagement and context columns (`Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`, `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, `Weekend`)[cite: 9].

## Preprocessing & Split
- **Encoding:** Applied `LabelEncoder` to `Revenue`, `Weekend`, `VisitorType`, and `Month`[cite: 9].
- **Train/Test Split:** Stratified `80/20` split (`test_size=0.2, random_state=42`), giving **2,466 test samples** (`0`: 2,084, `1`: 382)[cite: 9].

## Model & Hyperparameter Tuning
- **Baseline Estimator:** `DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, class_weight="balanced", random_state=42)`[cite: 9]
- **Tuning:** 5-fold `GridSearchCV` optimizing `scoring="f1"` over `max_depth` (`[4, 6, 8]`) and `min_samples_leaf` (`[20, 30, 40, 50]`)[cite: 9]

### Test Set Results (Baseline Model, $n = 2{,}466$)
- **F1-score:** `0.6065`[cite: 9]
- **Accuracy:** `0.83`[cite: 9]
- **Class `0` (No Revenue):** Precision `0.97`, Recall `0.82`, F1 `0.89`[cite: 9]
- **Class `1` (Revenue):** Precision `0.47`, Recall `0.85`, F1 `0.61`[cite: 9]
- **Confusion Matrix:** `[[1717, 367], [56, 326]]`[cite: 9]

### GridSearchCV Best Result (5-Fold CV)
- **Best F1 (CV):** `0.6267`[cite: 9]
- **Best Params:** `{"max_depth": 4, "min_samples_leaf": 40}`[cite: 9]

## Project Structure
```text
├── notebooks/
│   └── shop_smart_decision_tree.ipynb
├── data/
│   └── shop_smart_ecommerce.csv
├── requirements.txt
└── README.md
```

## Setup & Usage
```bash
pip install -r requirements.txt
jupyter notebook notebooks/shop_smart_decision_tree.ipynb
```
