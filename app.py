"""Приложение для анализа данных и прогноза цены автомобиля."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from phik import phik_matrix
from scipy import stats

import car_features as cf

ROOT = Path(__file__).parent
st.set_page_config(page_title="Цена автомобиля", layout="wide")


@st.cache_resource
def load_artifact():
    with open(ROOT / "model.pickle", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_train():
    df = pd.read_csv(ROOT / "data" / "cars_train.csv")
    return cf.parse_raw(df)


@st.cache_data
def correlation_matrix(data: pd.DataFrame, method: str) -> pd.DataFrame:
    if method == "phik":
        # Treat seat count as discrete, as in the notebook.
        matrix = phik_matrix(data, interval_cols=data.columns.drop("seats", errors="ignore").tolist(),
                             verbose=False, njobs=1)
        return matrix.reindex(index=data.columns, columns=data.columns)
    return data.corr(method=method)


def prepare(raw: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """Подготовить сырые данные для модели."""
    parsed = cf.parse_raw(raw)
    parsed[medians.index] = parsed[medians.index].fillna(medians)
    return cf.engineer(cf.add_brand(parsed))


def predictor_features(artifact, prepared: pd.DataFrame) -> np.ndarray:
    """Преобразовать признаки обученным препроцессором."""
    preprocessor = artifact["model"].regressor_.named_steps["pre"]
    return preprocessor.transform(prepared)


@st.cache_data
def load_comparison_inventory():
    artifact = load_artifact()
    raw = pd.read_csv(ROOT / "data" / "cars_train.csv")
    raw = raw.drop_duplicates(subset=raw.columns.drop("selling_price"))
    prepared = prepare(raw, artifact["train_medians"])
    return predictor_features(artifact, prepared), raw["selling_price"].to_numpy()


def model_weights(artifact) -> pd.DataFrame:
    pipe = artifact["model"].regressor_              # TransformedTargetRegressor -> fitted Pipeline
    names = pipe.named_steps["pre"].get_feature_names_out()
    coef = pipe.named_steps["ridge"].best_estimator_.coef_
    df = pd.DataFrame({"feature": names, "coef": coef})
    # target is log(price): coef -> % change of price per +1 std (numeric) / vs. base category (OHE)
    df["effect_pct"] = (np.exp(df["coef"]) - 1) * 100
    df["group"] = np.where(df["feature"].str.startswith("num__"), "числовой", "категориальный")
    df["feature"] = df["feature"].str.replace(r"^(num|cat)__", "", regex=True)
    return df


artifact = load_artifact()
train = load_train()

st.title("Предсказание цены подержанного автомобиля")

tab_eda, tab_predict, tab_weights = st.tabs(["EDA", "Предсказание", "Веса модели"])

# --------------------------------------------------------------------------- EDA
with tab_eda:
    st.subheader("Распределение цены")
    with st.expander("Как читать гистограмму, KDE и Q–Q график?"):
        st.markdown(r"""
**Нормальное и логнормальное.** Нормальное распределение симметрично. Если цена положительна,
а её логарифм примерно нормален, то сама цена примерно логнормальна: на обычной шкале у неё
длинный правый хвост. Переключите шкалу, чтобы увидеть разницу.

**Гистограмма и KDE.** Гистограмма разбивает цены на интервалы и считает наблюдения в каждом.
KDE оценивает плотность плавной кривой: она складывает небольшие «холмы» вокруг наблюдений.
Ширина этих холмов важна: слишком широкие могут скрыть пики, а слишком узкие — показать шум.

**Q–Q график.** По горизонтали — квантили нормального распределения, по вертикали — квантили
наблюдаемых цен на выбранной шкале. Если точки близки к прямой, нормальное распределение —
разумное приближение. Систематический изгиб или отклонения на концах показывают, где оно не подходит.
На логарифмической шкале этот график помогает проверить логнормальность исходных цен.
        """)
    control_scale, control_kde, control_fits, control_qq = st.columns(4)
    log_scale = control_scale.toggle("Логарифмическая шкала", value=True)
    use_kde = control_kde.toggle("KDE вместо гистограммы")
    show_fit = control_fits.toggle("Подогнанное распределение")
    show_qq = control_qq.toggle("Q–Q график")

    raw_prices = train.loc[train["selling_price"] > 0, "selling_price"].to_numpy(dtype=float)
    # Bin the log prices directly instead of putting linear bins on a log axis.
    prices = np.log10(raw_prices) if log_scale else raw_prices
    price_label = "log₁₀(цена)" if log_scale else "Цена"
    show_density = use_kde or show_fit
    grid = np.linspace(prices.min(), prices.max(), 500)
    if use_kde:
        fig = px.line(x=grid, y=stats.gaussian_kde(prices)(grid))
        fig.update_traces(name="KDE", showlegend=show_fit)
    else:
        fig = px.histogram(x=prices, nbins=80, histnorm="probability density" if show_fit else None)
        fig.update_traces(name="Гистограмма", showlegend=show_fit)
    if show_fit:
        if log_scale:
            name = "Нормальное"
            fitted = stats.norm.pdf(grid, *stats.norm.fit(prices))
        else:
            name = "Логнормальное"
            fitted = stats.lognorm.pdf(grid, *stats.lognorm.fit(prices, floc=0))
        fig.add_scatter(x=grid, y=fitted, mode="lines", name=name, line={"dash": "dash"})
    fig.update_layout(xaxis_title=price_label,
                      yaxis_title="Плотность" if show_density else "Число автомобилей")
    st.plotly_chart(fig, width="stretch")

    if show_qq:
        (theoretical, observed), (slope, intercept, _) = stats.probplot(prices, dist="norm")
        reference = theoretical[[0, -1]]
        qq = px.scatter(x=theoretical, y=observed, opacity=0.45,
                        title=f"Нормальный Q–Q: {price_label}")
        qq.add_scatter(x=reference, y=slope * reference + intercept, mode="lines", name="Опорная прямая")
        qq.update_layout(xaxis_title="Теоретические квантили нормального распределения",
                         yaxis_title=price_label)
        st.plotly_chart(qq, width="stretch")

    st.subheader("Распределение признаков по группам")
    with st.expander("Откуда берутся несколько пиков?"):
        st.markdown("""
**Мультимодальное распределение** имеет несколько пиков. Такое может получиться из смеси
групп: например, цены бюджетных и премиальных автомобилей могут образовать два пика, даже
если внутри каждой группы распределение примерно нормальное и имеет один пик.

Две гауссовы компоненты не обязательно дают два пика: если их центры близки или одна группа
очень мала, смесь может остаться одновершинной. Переключите группировку, чтобы проверить,
совпадают ли пики общей кривой с пиками отдельных групп.
        """)
    feature_labels = {
        "max_power": "Мощность", "km_driven": "Пробег, км", "year": "Год выпуска",
        "engine": "Объём двигателя", "torque": "Крутящий момент", "mileage": "Топливная экономичность",
        "selling_price": "Цена",
    }
    group_labels = {
        "transmission": "КПП", "fuel": "Топливо", "seller_type": "Тип продавца", "owner": "Владелец",
    }
    feature_control, group_control, color_control, scale_control = st.columns([2, 2, 1, 1], vertical_alignment="bottom")
    feature = feature_control.selectbox("Признак", list(feature_labels), format_func=feature_labels.get)
    use_color = color_control.toggle("Разбить по группам", value=True)
    feature_log_scale = scale_control.toggle("Логарифмическая шкала", key="feature_kde_log_scale")
    color_by = group_control.selectbox("Цвет по категории", list(group_labels), format_func=group_labels.get,
                                      disabled=not use_color)
    values_by_group = train[[feature, color_by]].dropna(subset=[feature])
    feature_label = feature_labels[feature]
    if feature_log_scale:
        positive = values_by_group[feature] > 0
        excluded = int((~positive).sum())
        values_by_group = values_by_group.loc[positive].assign(**{feature: np.log10(values_by_group.loc[positive, feature])})
        feature_label = f"log₁₀({feature_label})"
        if excluded:
            st.caption(f"Неположительных значений исключено: {excluded:,}.")
    all_values = values_by_group[feature]
    grid = np.linspace(all_values.min(), all_values.max(), 500)
    groups = values_by_group.groupby(color_by)[feature] if use_color else [("Все автомобили", all_values)]
    curves = []
    for group_name, values in groups:
        values = values.dropna()
        if len(values) < 5 or values.nunique() < 2:
            continue
        curves.append(pd.DataFrame({"value": grid, "density": stats.gaussian_kde(values)(grid),
                                    "group": f"{group_name} (n={len(values):,})"}))
    if curves:
        feature_fig = px.line(pd.concat(curves, ignore_index=True), x="value", y="density",
                              color="group" if use_color else None,
                              labels={"value": feature_label, "density": "Плотность",
                                      "group": group_labels[color_by]})
        st.plotly_chart(feature_fig, width="stretch")
        if use_color:
            st.caption("Плотность оценивается отдельно для каждой группы, чтобы сравнить форму распределений. "
                       "Группы с менее чем 5 наблюдениями или без разброса не показаны.")
        else:
            st.caption(f"Общее распределение без разбивки на группы: {len(all_values):,} автомобилей.")

    st.subheader("Корреляции")
    with st.expander("Чем отличаются коэффициенты корреляции?"):
        st.markdown(r"""
- **Пирсон** измеряет линейную связь по исходным значениям. Удобен, когда облако точек похоже
  на наклонную прямую; большие выбросы могут сильно менять ответ.
- **Спирмен** — корреляция Пирсона на рангах. Измеряет монотонную связь: значения могут расти
  вместе по кривой, а не по прямой.
- **Кендалл** сравнивает порядок пар: как часто два признака упорядочивают пару машин одинаково
  или противоположно. Вариант $\tau_b$ учитывает совпавшие значения.
- **$\phi_K$** ищет зависимость по таблице частот. Может заметить немонотонную связь и работать
  с категориями. У него нет знака, а для числовых признаков результат зависит от разбиения на интервалы.

Разные числа не обязательно противоречат друг другу: коэффициенты измеряют разные свойства связи.
        """)
    method_labels = {"pearson": "Pearson", "spearman": "Spearman", "kendall": "Kendall", "phik": "φₖ"}
    methods = st.multiselect("Коэффициенты", list(method_labels), default=["spearman"],
                             format_func=method_labels.get)
    corr_data = train.select_dtypes("number")
    matrices = {method: correlation_matrix(corr_data, method) for method in methods}
    show_pair = None
    if len(methods) > 1:
        min_gap = st.slider("Минимальное различие", 0.01, 2.00, 0.10, step=0.01)
        max_gap = np.zeros((corr_data.shape[1], corr_data.shape[1]))
        for i, left in enumerate(methods):
            for right in methods[i + 1:]:
                lhs, rhs = matrices[left], matrices[right]
                if "phik" in (left, right):
                    # Compare strengths only when one of the coefficients is unsigned.
                    lhs, rhs = lhs.abs(), rhs.abs()
                np.fmax(max_gap, (lhs - rhs).abs().to_numpy(), out=max_gap)
        show_pair = max_gap >= min_gap
        np.fill_diagonal(show_pair, False)
        st.caption("Пара видна, если хотя бы два выбранных коэффициента различаются не меньше порога. "
                   "Для сравнения с φₖ берём модуль знакового коэффициента; "
                   "на графиках исходные знаки сохранены.")

    if not methods:
        st.info("Выберите хотя бы один коэффициент.")
    elif show_pair is not None and not show_pair.any():
        st.info("Нет пар с таким различием. Попробуйте уменьшить порог.")
    else:
        for i in range(0, len(methods), 2):
            row = methods[i:i + 2]
            for panel, method in zip(st.columns(len(row)), row):
                corr = matrices[method]
                if show_pair is not None:
                    corr = corr.where(show_pair)
                fig = px.imshow(corr, text_auto=".2f", title=method_labels[method],
                                color_continuous_scale="Blues" if method == "phik" else "RdBu_r",
                                zmin=0 if method == "phik" else -1, zmax=1)
                fig.update_traces(hoverongaps=False)
                panel.plotly_chart(fig, width="stretch")

    st.subheader("Цена по маркам")
    by_brand = train.assign(brand=train["name"].str.split().str[0])
    order = by_brand.groupby("brand")["selling_price"].median().sort_values().index
    st.plotly_chart(
        px.box(by_brand, x="brand", y="selling_price", log_y=True, category_orders={"brand": list(order)}),
        width="stretch",
    )

# ------------------------------------------------------------------- Prediction
with tab_predict:
    with st.expander("Почему прогноз связан с условным средним?"):
        st.markdown(r"""
Если зафиксировать все признаки автомобиля $X=x$, цены похожих машин всё равно могут различаться.
При **квадратичной ошибке** лучший точечный прогноз — условное среднее $E[Y\mid X=x]$:
оно минимизирует ожидаемый квадрат ошибки для машин с такими признаками.

Наша модель обучена предсказывать **логарифм цены**, а затем переводит прогноз обратно.
Поэтому её результат приближает $\exp(E[\log Y\mid X=x])$, а не среднюю цену на обычной шкале.
Гистограмма под прогнозом показывает фактические цены ближайших машин для сравнения,
но не является прогнозным интервалом.
        """)
    mode = st.radio("Источник данных", ["Ввести вручную", "Загрузить CSV"], horizontal=True)
    raw = None

    if mode == "Загрузить CSV":
        st.caption("Формат как у cars_test.csv: name, year, km_driven, fuel, seller_type, transmission, "
                   "owner, mileage, engine, max_power, torque, seats (selling_price — опционально).")
        up = st.file_uploader("CSV-файл", type="csv")
        if up is not None:
            raw = pd.read_csv(up)
            missing = set(artifact["raw_columns"]) - set(raw.columns)
            if missing:
                st.error(f"В файле не хватает столбцов: {sorted(missing)}")
                raw = None
    else:
        brands = sorted(train["name"].str.split().str[0].unique())
        defaults = {
            "car_brand": "Maruti", "car_model_name": "Swift VDI", "car_year": 2015, "car_km": 60_000,
            "car_mileage": 20.0, "car_engine": 1248, "car_power": 74.0, "car_torque": 190.0,
            "car_rpm": 2000, "car_seats": 5,
        }
        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value
        if st.button("Случайный автомобиль и прогноз"):
            examples = pd.read_csv(ROOT / "data" / "cars_test.csv", usecols=artifact["raw_columns"])
            parsed = cf.parse_raw(examples).dropna()
            parsed = parsed[parsed["name"].str.split().str[0].isin(brands)]
            car = parsed.sample(n=1).iloc[0]
            brand, _, model_name = car["name"].partition(" ")
            # Set widget state before creating the form so the sampled car is editable.
            st.session_state.update({
                "car_brand": brand, "car_model_name": model_name,
                "car_year": int(car["year"]), "car_km": int(car["km_driven"]),
                "car_fuel": car["fuel"], "car_seller": car["seller_type"],
                "car_transmission": car["transmission"], "car_owner": car["owner"],
                "car_mileage": float(car["mileage"]), "car_engine": int(car["engine"]),
                "car_power": float(car["max_power"]), "car_torque": float(car["torque"]),
                "car_rpm": int(car["max_torque_rpm"]), "car_seats": int(car["seats"]),
                "manual_car": examples.loc[[car.name]], "random_example": True,
            })
        with st.form("manual"):
            a, b, c = st.columns(3)
            brand = a.selectbox("Марка", brands, key="car_brand")
            model_name = a.text_input("Модель (необязательно)", key="car_model_name")
            year = a.number_input("Год выпуска", 1990, 2021, key="car_year")
            km = a.number_input("Пробег, км", 0, 1_000_000, step=5_000, key="car_km")
            fuel = b.selectbox("Топливо", sorted(train["fuel"].unique()), key="car_fuel")
            seller = b.selectbox("Продавец", sorted(train["seller_type"].unique()), key="car_seller")
            trans = b.selectbox("КПП", sorted(train["transmission"].unique()), key="car_transmission")
            owner = b.selectbox("Владелец", ["First Owner", "Second Owner", "Third Owner",
                                             "Fourth & Above Owner", "Test Drive Car"], key="car_owner")
            mileage = c.number_input("Топливная экономичность (км/л или км/кг)", 0.0, 50.0, key="car_mileage")
            engine = c.number_input("Объём, CC", 600, 5000, key="car_engine")
            power = c.number_input("Мощность, bhp", 30.0, 500.0, key="car_power")
            torque = c.number_input("Крутящий момент, Nm", 40.0, 1000.0, key="car_torque")
            rpm = c.number_input("Обороты макс. момента", 1000, 7000, key="car_rpm")
            seats = c.selectbox("Мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], key="car_seats")
            if st.form_submit_button("Предсказать"):
                st.session_state["random_example"] = False
                st.session_state["manual_car"] = pd.DataFrame([{
                    "name": f"{brand} {model_name}", "year": year, "km_driven": km, "fuel": fuel,
                    "seller_type": seller, "transmission": trans, "owner": owner,
                    "mileage": f"{mileage} {'km/kg' if fuel in ('CNG', 'LPG') else 'kmpl'}",
                    "engine": f"{engine} CC", "max_power": f"{power} bhp",
                    "torque": f"{torque}Nm@ {rpm}rpm", "seats": seats,
                }])
        raw = st.session_state.get("manual_car")

    if raw is not None:
        try:
            prepared = prepare(raw, artifact["train_medians"])
            pred = artifact["model"].predict(prepared)
        except (KeyError, TypeError, ValueError) as e:
            st.error(f"Не удалось сделать предсказание: {e}")
        else:
            out = raw.copy()
            out.insert(0, "predicted_price", pred.round(-3))
            if len(out) == 1:
                if mode == "Ввести вручную" and st.session_state.get("random_example"):
                    st.caption(f"Случайный автомобиль из тестовой выборки: {out['name'].iloc[0]}")
                st.success(f"Предсказанная цена: **{pred[0]:,.0f}**")
                st.subheader("Фактические цены похожих автомобилей")
                neighbor_count = st.select_slider("Число ближайших автомобилей", [20, 50, 100, 200], value=50)
                reference_x, reference_prices = load_comparison_inventory()
                query = predictor_features(artifact, prepared)[0]
                distance_sq = np.sum((reference_x - query) ** 2, axis=1)
                closest = np.argsort(distance_sq, kind="stable")[:neighbor_count]
                nearby_prices = reference_prices[closest]
                local = px.histogram(x=nearby_prices, nbins=20, labels={"x": "Фактическая цена"})
                local.update_layout(yaxis_title="Число автомобилей", xaxis_range=[
                    min(nearby_prices.min(), pred[0]) * 0.98, max(nearby_prices.max(), pred[0]) * 1.02,
                ])
                median_price = float(np.median(nearby_prices))
                predicted_price = float(pred[0])
                local.update_layout(legend={"orientation": "h", "y": 1.03, "yanchor": "bottom"})
                if median_price == predicted_price:
                    local.add_vline(x=median_price, line_color="#b45f14", line_width=3,
                                    showlegend=True, name=f"Медиана и прогноз: {median_price:,.0f}")
                else:
                    local.add_vline(x=median_price, line_color="#64748b", line_dash="dot", line_width=3,
                                    showlegend=True, name=f"Медиана соседей: {median_price:,.0f}")
                    local.add_vline(x=predicted_price, line_color="#b45f14", line_dash="dash", line_width=2,
                                    showlegend=True, name=f"Прогноз модели: {predicted_price:,.0f}")
                st.plotly_chart(local, width="stretch")
                st.caption("Соседи выбраны по расстоянию между всеми признаками, которые получает модель, "
                           "после стандартизации и кодирования категорий. Это цены аналогов, "
                           "а не прогнозный интервал: даже ближайшие автомобили могут отличаться.")
            if "selling_price" in out:
                rel = (out["predicted_price"] - out["selling_price"]) / out["selling_price"]
                st.metric("Доля прогнозов с ошибкой ≤ 10%", f"{(rel.abs() <= 0.1).mean():.1%}")
            st.dataframe(out, width="stretch")
            st.download_button("Скачать CSV с предсказаниями", out.to_csv(index=False), "predictions.csv")

# ---------------------------------------------------------------------- Weights
with tab_weights:
    w = model_weights(artifact)
    with st.expander("Что означает изменение цены в процентах?"):
        st.markdown(r"""
Модель предсказывает логарифм цены. Если вклад признака в логарифм меняется на $\beta$,
сама предсказанная цена умножается на $e^\beta$. Поэтому `effect_pct` — это
$100(e^\beta-1)$. Например, $\beta=0.10$ соответствует росту прогноза примерно на **10.5%**.

- **Числовой признак:** изменение при росте на одно стандартное отклонение.
- **Категориальный признак:** отличие от базовой категории. Например, вес для дизеля
  показывает отличие от бензина, если бензин — базовая категория.

Остальные входы модели считаются неизменными. Это описание прогноза, а не причинный эффект.
        """)
    group = st.radio("Признаки", ["все", "числовой", "категориальный"], horizontal=True)
    top = st.slider("Показать топ по модулю", 5, len(w), min(25, len(w)))
    shown = w if group == "все" else w[w["group"] == group]
    shown = shown.reindex(shown["coef"].abs().sort_values(ascending=False).index).head(top)
    fig = px.bar(shown.iloc[::-1], x="effect_pct", y="feature", color="group", orientation="h",
                 labels={"effect_pct": "Изменение цены, %", "feature": ""}, height=max(400, 22 * len(shown)))
    st.plotly_chart(fig, width="stretch")
    with st.expander("Таблица весов"):
        st.dataframe(w.sort_values("coef", key=np.abs, ascending=False), width="stretch")
