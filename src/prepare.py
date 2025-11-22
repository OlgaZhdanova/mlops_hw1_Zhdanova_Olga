import pandas as pd
from sklearn.model_selection import train_test_split
import os
import yaml

# загружаем параметры из params.yaml
params = yaml.safe_load(open("params.yaml"))
split_ratio = params["prepare"]["split_ratio"]
random_state = params["prepare"]["random_state"]

# читаем сырые данные
df = pd.read_csv("data/raw/data.csv")

# сплит train/test
train, test = train_test_split(df, test_size=split_ratio, random_state=random_state)

# создаём папку processed
os.makedirs("data/processed", exist_ok=True)

# сохраняем сплиты
train.to_csv("data/processed/train.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

print("Data preparation finished. Files saved in data/processed/")


