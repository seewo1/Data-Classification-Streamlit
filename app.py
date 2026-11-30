import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Классификация, метод KNN", layout="wide")
st.title("Классификация, метод KNN")

ID_COL = "customer_id"


def build_dataset(df, target):
    """Отбрасывает константные колонки, кодирует категориальные, чистит NaN."""
    df = df[[c for c in df.columns if len(df[c].unique()) > 1]]
    y = df[target].astype(str)
    X = df.drop(columns=[target, ID_COL], errors="ignore")
    X = pd.get_dummies(X).dropna()
    return X, y.loc[X.index]


def fit_knn(X, y, k):
    scaler = MinMaxScaler().fit(X)
    Xs = np.nan_to_num(scaler.transform(X), nan=0.0)
    Xtr, Xte, ytr, yte = train_test_split(
        Xs, y.to_numpy(), test_size=0.2, random_state=42
    )
    model = KNeighborsClassifier(k).fit(Xtr, ytr)
    return model, scaler, X.columns, accuracy_score(yte, model.predict(Xte))


def predict(model, scaler, columns, df):
    X = df.drop(columns=[ID_COL], errors="ignore")
    X = pd.get_dummies(X).reindex(columns=columns, fill_value=0)
    X = np.nan_to_num(scaler.transform(X), nan=0.0)
    return model.predict(X)


train_file = st.file_uploader("Файл с данными (xlsx)", type=["xlsx"])
if not train_file:
    st.stop()

df = pd.read_excel(train_file)
st.write(f"Строк в файле: **{len(df)}**")

target = st.selectbox("Что предсказываем", ["churn", "gender"])
if target not in df.columns:
    st.error(f"В файле нет колонки «{target}»")
    st.stop()

X, y = build_dataset(df, target)
k = st.slider("Число соседей K", 1, 50, 20)
model, scaler, columns, acc = fit_knn(X, y, k)
st.metric(f"Точность модели ({target})", f"{acc:.4f}")

st.subheader("Предсказание на новом файле (опционально)")
new_file = st.file_uploader(
    "xlsx без целевой переменной", type=["xlsx"], key="new"
)
if new_file:
    new_df = pd.read_excel(new_file)
    preds = predict(model, scaler, columns, new_df)

    if target == "churn":
        st.metric("Предсказано ушедших", int((preds == "1").sum()))
    else:
        for cls in sorted(set(preds)):
            st.metric(cls, int((preds == cls).sum()))

    ids = new_df[ID_COL] if ID_COL in new_df.columns else range(len(preds))
    st.dataframe(pd.DataFrame({"customer_id": ids, "prediction": preds}))
