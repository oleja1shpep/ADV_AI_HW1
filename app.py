from pathlib import Path

import joblib
import phik
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import streamlit as st

st.markdown(
    """
    <style>
        .block-container {
            max-width: 1300px;
            padding-left: 2rem;
            padding-right: 2rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)

MODEL_PATH = Path(__file__).parent / "car_price_model.pickle"
TRAIN_DF_PATH = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
TEST_DF_PATH = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_test.csv"

TARGET_COL = "selling_price"
FEATURES = ["name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner", "mileage", "engine", "max_power", "torque", "seats"]


# функции для обработки данных, работы модели итп:

def from_str_to_float(df: pd.DataFrame):
    df["mileage"] = df["mileage"].apply(lambda x: float(x.split()[0]) if not(pd.isna(x)) else x)
    df["engine"] = df["engine"].apply(lambda x: float(x.split()[0]) if not(pd.isna(x)) else x)
    df["max_power"] = df["max_power"].apply(lambda x: float(x.split()[0]) if not(pd.isna(x)) and len(x.split()) == 2 else 0 if not(pd.isna(x)) else x)
    return df

def drop_row_duplicates(df: pd.DataFrame):
    feature_columns: list = list(df.columns)
    feature_columns.pop(feature_columns.index(TARGET_COL))
    return df.drop_duplicates(feature_columns, keep="first").reset_index().drop(columns=["index"])

def prepare_torque(df: pd.DataFrame):
    def extract_torque(x):
        if pd.isna(x):
            return x
        txt = []
        for char in x:
            char: str
            if char.isnumeric() or (char in " .-"):
                txt.append(char)
        return float("".join(txt).strip().split()[0])

    def extract_max_torque_rpm(x):
        if pd.isna(x):
            return x
        txt = []
        for char in x:
            char: str
            if char.isnumeric() or (char in " .-"):
                txt.append(char)
        result = "".join(txt).strip().split()[-1]
        return float(result) if "-" not in result else float(result.split("-")[-1])

    df["max_torque_rpm"] = df["torque"].apply(extract_max_torque_rpm)
    df["torque"] = df["torque"].apply(extract_torque)

    return df


def fill_nan_in_df(df: pd.DataFrame, medians: dict):
    df["mileage"] = df["mileage"].replace(0, np.nan)

    for col in df.columns:
        if col in medians:
            df[col] = df[col].fillna(medians[col])

    df["engine"] = df["engine"].astype(int)
    df["seats"] = df["seats"].astype(int)

    return df


def filter_outliers(df: pd.DataFrame):
    df = df[
        (df["max_power"] < 300) & (df["max_power"] > 0) & \
        (df["torque"] < 700) & \
        (df["max_torque_rpm"] < 20000) & \
        (df["torque"] < 30000) & \
        (df["km_driven"] < 5e5)
    ].reset_index().drop(columns="index")
    return df


def extract_fetatures_from_name(df: pd.DataFrame, allowed_brands: list, allowed_models: list):
    df["brand"] = df["name"].apply(lambda x: x.split()[0]).apply(lambda x: x if x in allowed_brands else "OTHER")
    df["model"] = df["name"].apply(lambda x: x.split()[1]).apply(lambda x: x if x in allowed_models else "OTHER")
    return df

def transform_features(df: pd.DataFrame):
    """
    df: filtered dataframe
    """
    df["year^2"] = df["year"] ** 2
    df["consumption"] = 1 / (df["mileage"])

    df["log_torque"] = np.log1p(df["torque"])
    df["log_max_power"] = np.log1p(df["max_power"])

    return df


def prepare_dataset(df, medians, brands, models, drop_duplacates=True):
    df = from_str_to_float(df)
    if drop_duplacates:
        df = drop_row_duplicates(df)
    df = prepare_torque(df)
    df = fill_nan_in_df(df, medians)
    df = filter_outliers(df)
    df = extract_fetatures_from_name(df, brands, models)
    df = transform_features(df)
    return df



# Графики:

def pairplot_hist(df: pd.DataFrame):
    g = sns.pairplot(
        df.select_dtypes("number"),
        corner=True
    )
    return g.figure


def correlation_heatmap(df: pd.DataFrame, method="pearson"):
    """
    method (str): 'pearson' or 'spearman' or 'phik'
    """
    if method == "phik":
        corr = df.phik_matrix()
    else:
        corr = df.select_dtypes("number").corr(method)

    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(corr, ax=ax)

    ax.set_title(f"Correlation matrix ({method})")
    fig.tight_layout()

    return fig

def categorical_boxplots(df: pd.DataFrame):
    tmp = df.select_dtypes(include=["object"]).join(df[["selling_price"]])
    columns = list(tmp.columns)

    columns.pop(columns.index("selling_price"))

    flag = "name" in columns
    if flag:
        columns.pop(columns.index("name"))

    fig, ax = plt.subplots(len(columns) + 1 if flag else len(columns), 1, figsize = (10, len(columns) * 7))

    for i, col in enumerate(columns):
        if col != "name":
            sns.boxplot(
                data=tmp,
                x=col,
                y="selling_price",
                ax=ax[i]
            )
            ax[i].set_yscale("log")
            ax[i].set_title(f"Распределение selling price по признаку {col}")
            ax[i].set_xlabel(col)
            ax[i].set_ylabel("selling price")
    if flag:
        top_names = df["name"].value_counts().head(10).index
        
        sns.boxplot(
            data=df[df["name"].isin(top_names)],
            x="name",
            y="selling_price",
            order=top_names,
            ax=ax[-1]
        )

        ax[-1].tick_params(axis="x", rotation=90)
        ax[-1].set_title("Распределение selling_price по 10 самым популярным названиям авто")

    plt.tight_layout()
    return fig

def plot_model_coefs(coefs, bins=30):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.hist(np.log10(np.abs(coefs)), bins=bins)
    ax.set_xlabel("Логарифм модуля весов")
    ax.set_ylabel("Количество")
    return fig

# виджеты, ресурсы streamlit:

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_dataset(medians, train=True):
    df = pd.read_csv(TRAIN_DF_PATH) if train else pd.read_csv(TEST_DF_PATH)
    return filter_outliers(fill_nan_in_df(prepare_torque(drop_row_duplicates(from_str_to_float(df))), medians))


if not MODEL_PATH.exists():
    st.error("Нет файла car_price_model.pickle. Сначала выполните ноутбук research.ipynb.")
    st.stop()


artefacts = load_model()
model = artefacts["model"]
medians = artefacts["medians"]
brands = artefacts["brands"]
models = artefacts["models"]

df_train = load_dataset(medians, train=True)


st.title("ADV ML HW1")
st.header("Графики в рамках EDA")

@st.fragment
def pairplot_block():
    st.subheader("Распределение selling price по всем числовым признакам")

    if st.button("Построить Pairplot", help="Долго..."):
        with st.spinner("Строим Pairplot... Это может занять некоторое время"):
            fig = pairplot_hist(df_train)
            st.pyplot(fig)
            plt.close(fig)

@st.fragment
def correlation_and_hist_plot_block():
    left, right = st.columns(2)
    with left:
        st.subheader("Коэффициент корреляции пирсона для вещественных признаков")
        fig = correlation_heatmap(df_train, "pearson")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Коэффициент корреляции спирмана для вещественных признаков")
        fig = correlation_heatmap(df_train, "spearman")
        st.pyplot(fig)
        plt.close(fig)

    left, _ = st.columns(2)
    with left:
        st.subheader("Матрица Phi_k для всех признаков")
        fig = correlation_heatmap(df_train, "phik")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Распределение selling price внутри каждого категориального признака")
    fig = categorical_boxplots(df_train)
    st.pyplot(fig)
    plt.close(fig)


@st.fragment
def prediction_block():
    st.header("Прогноз по файлу")
    st.warning("!!! Пропуски (NaN) в категориальных признаках НЕ поддерживаются !!!")

    uploaded = st.file_uploader("CSV с данными авто", type="csv")  # пока файла нет – None
    if uploaded is None:
        st.info("Загрузите CSV с теми же колонками, что ждёт модель.")
    else:
        df = pd.read_csv(uploaded)
        missing = [column for column in FEATURES if column not in df.columns]
        
        if missing:
            st.error(f"В файле нет колонок: {', '.join(missing)}")
        else:
            pred = model.predict(prepare_dataset(df.copy(), medians, brands, models, drop_duplacates=False))
            result = df.copy()
            result["predicted_price"] = pred
            st.dataframe(result, hide_index=True)
            st.download_button(
                "Скачать прогнозы",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
                on_click="ignore",  # скачивание не перезапускает файл
            )

@st.fragment
def model_coefs_block():
    st.header("Распределение log10 модулей весов модели")
    left, _ = st.columns(2)
    with left:
        bins = st.slider(
            "Количество бинов",
            min_value=10,
            max_value=100,
            value=30,
            step=1
        )

        fig = plot_model_coefs(model[-1].coef_, bins=bins)

        st.pyplot(fig)
        plt.close(fig)

pairplot_block()

correlation_and_hist_plot_block()

model_coefs_block()

prediction_block()