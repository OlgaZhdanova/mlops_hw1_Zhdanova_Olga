import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import mlflow
import yaml

# загружаем параметры
params = yaml.safe_load(open("params.yaml"))
train_params = params["train"]

# загружаем данные
train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

X_train = train.drop("species", axis=1)
y_train = train["species"]
X_test = test.drop("species", axis=1)
y_test = test["species"]

# логирование в mlflow
mlflow.start_run()

# инициализация модели
model = LogisticRegression(C=train_params["C"], random_state=train_params["random_state"], max_iter=500)
mlflow.log_param("model_type", train_params["model_type"])
mlflow.log_param("C", train_params["C"])

# обучение
model.fit(X_train, y_train)

# предсказания
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# логируем метрику
mlflow.log_metric("accuracy", acc)

# сохраняем модель
joblib.dump(model, "model.pkl")
mlflow.log_artifact("model.pkl")

mlflow.end_run()

print(f"Training finished. Accuracy: {acc}")

