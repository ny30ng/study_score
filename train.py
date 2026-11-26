import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. 데이터 불러오기
data = pd.read_csv("data/student-mat.csv", sep=";")

# 2. 사용할 데이터 선택
features = ["G1", "G2", "studytime", "absences", "failures", "freetime"]
X = data[features]
y = data["G3"]

# 3. 학습 데이터와 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. 두 가지 모델 학습
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(random_state=42)
}

best_model = None
best_score = -float("inf")

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5

    print(f"\n{name}")
    print(f"R2 Score: {r2:.3f}")
    print(f"MAE: {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")

    if r2 > best_score:
        best_score = r2
        best_model = model

# 5. 가장 성능이 좋은 모델 저장
joblib.dump(best_model, "model.joblib")

print("\nBest model saved!")