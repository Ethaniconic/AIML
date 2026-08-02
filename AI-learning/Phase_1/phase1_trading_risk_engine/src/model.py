import joblib
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from src.config import (
    PCA_COMPONENTS, TEST_SIZE, RANDOM_STATE, SCALER_PATH, PCA_PATH, MODEL_PATH
)
from src.data_loader import fetch_real_market_data, engineer_technical_features

class MarketRiskPipeline:
    def __init__(self):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE)
        self.model = XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.03,
            random_state=RANDOM_STATE,
            eval_metric="logloss"
        )

    def train_and_save(self):
        raw_df = fetch_real_market_data()
        X, y = engineer_technical_features(raw_df)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, shuffle=False
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        X_train_pca = self.pca.fit_transform(X_train_scaled)
        X_test_pca = self.pca.transform(X_test_scaled)

        self.model.fit(X_train_pca, y_train)

        preds = self.model.predict(X_test_pca)
        print("\n=== TRAINED ON REAL MARKET DATA ===")
        print(f"Preserved PCA Features: {self.pca.n_components_}")
        print(f"Test Accuracy:         {accuracy_score(y_test, preds) * 100:.2f}%")
        print("\nClassification Report:\n", classification_report(y_test, preds))

        joblib.dump(self.scaler, SCALER_PATH)
        joblib.dump(self.pca, PCA_PATH)
        joblib.dump(self.model, MODEL_PATH)
        print(f"[ARTIFACTS] Saved model, scaler and PCA pipeline to 'artifacts/' folder.")

if __name__ == "__main__":
    pipeline = MarketRiskPipeline()
    pipeline.train_and_save()