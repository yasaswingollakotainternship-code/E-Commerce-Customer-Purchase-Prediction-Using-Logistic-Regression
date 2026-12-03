import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, RocCurveDisplay
)


def generate_browsing_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    device = rng.choice(['Mobile', 'Desktop', 'Tablet'], size=n, p=[0.55, 0.35, 0.10])
    traffic_source = rng.choice(
        ['Organic Search', 'Paid Ads', 'Social Media', 'Direct', 'Email'],
        size=n, p=[0.30, 0.25, 0.20, 0.15, 0.10]
    )
    is_returning = rng.binomial(n=1, p=0.58, size=n)
    pages_viewed = rng.poisson(lam=6.5, size=n) + 1
    session_duration_sec = np.clip(
        rng.exponential(scale=240, size=n) + pages_viewed * 15, 15, 3600
    )
    items_added_to_cart = rng.binomial(n=np.minimum(pages_viewed, 8), p=0.22)
    past_purchases = np.where(is_returning == 1, rng.poisson(lam=3.2, size=n), 0)
    discount_used = rng.binomial(n=1, p=0.32, size=n)

    log_odds = (
        -3.2
        + 0.14 * pages_viewed
        + 0.0022 * session_duration_sec
        + 1.35 * items_added_to_cart
        + 0.22 * past_purchases
        + 0.45 * is_returning
        + 0.35 * discount_used
        + np.where(device == 'Desktop', 0.30, np.where(device == 'Tablet', 0.05, -0.10))
        + np.where(
            traffic_source == 'Email', 0.55,
            np.where(traffic_source == 'Organic Search', 0.25,
            np.where(traffic_source == 'Paid Ads', 0.15, -0.15))
        )
    )

    prob_purchase = 1 / (1 + np.exp(-log_odds))
    purchased = rng.binomial(n=1, p=prob_purchase)

    df = pd.DataFrame({
        'pages_viewed': pages_viewed,
        'session_duration_sec': np.round(session_duration_sec, 1),
        'items_added_to_cart': items_added_to_cart,
        'past_purchases': past_purchases,
        'is_returning_customer': is_returning,
        'discount_used': discount_used,
        'device_type': device.astype(object),
        'traffic_source': traffic_source.astype(object),
        'purchased': purchased
    })

    # Inject small missingness to demonstrate preprocessing pipeline
    miss_idx = rng.choice(n, size=75, replace=False)
    df.loc[miss_idx[:45], 'session_duration_sec'] = np.nan
    df.loc[miss_idx[45:], 'device_type'] = np.nan
    return df


def main():
    # 1. Load / generate dataset (replace with pd.read_csv("your_data.csv") if using external CSV)
    df = generate_browsing_data()
    print("Shape:", df.shape)
    print("Conversion Rate:", f"{df['purchased'].mean():.2%}")

    # 2. Exploratory pattern check
    print("\nConversion Rate by Items Added to Cart:")
    print(df.groupby('items_added_to_cart')['purchased'].agg(['count', 'mean']))

    # 3. Split features and target
    X = df.drop(columns=['purchased'])
    y = df['purchased']

    num_cols = [
        'pages_viewed', 'session_duration_sec', 'items_added_to_cart',
        'past_purchases', 'is_returning_customer', 'discount_used'
    ]
    cat_cols = ['device_type', 'traffic_source']

    # 4. Preprocessing + Logistic Regression pipeline
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipe, num_cols),
        ('cat', cat_pipe, cat_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    clf_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', LogisticRegression(max_iter=1000, random_state=42))
    ])

    clf_pipeline.fit(X_train, y_train)

    # 5. Predictions & Evaluation
    y_pred = clf_pipeline.predict(X_test)
    y_prob = clf_pipeline.predict_proba(X_test)[:, 1]

    print(f"\nAccuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # 6. Feature coefficients & odds ratios
    ohe_cols = list(
        clf_pipeline.named_steps['preprocessor']
        .named_transformers_['cat']['onehot']
        .get_feature_names_out(cat_cols)
    )
    feature_names = num_cols + ohe_cols
    coefs = clf_pipeline.named_steps['model'].coef_[0]

    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coef': coefs,
        'odds_ratio': np.exp(coefs)
    }).sort_values(by='coef', ascending=False)
    print("\nFeature Coefficients:\n", coef_df.round(3))

    # 7. Plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.heatmap(
        confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
        ax=axes[0], xticklabels=['No Purchase', 'Purchased'], yticklabels=['No Purchase', 'Purchased']
    )
    axes[0].set_title('Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[1], name='Logistic Regression')
    axes[1].plot([0, 1], [0, 1], 'k--', label='Baseline')
    axes[1].set_title('ROC Curve')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('model_evaluation.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    main()
