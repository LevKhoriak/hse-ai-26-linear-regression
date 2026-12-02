"""Общая предобработка для ноутбука и приложения."""
import re

import numpy as np
import pandas as pd

KGM_TO_NM = 9.80665
NUM_COLS_RAW = ["mileage", "engine", "max_power"]
FILL_COLS = ["mileage", "engine", "max_power", "torque", "max_torque_rpm", "seats"]
CAT_COLS = ["fuel", "seller_type", "transmission", "owner", "brand"]


def _leading_number(s: pd.Series) -> pd.Series:
    """Извлечь первое число из строки."""
    return pd.to_numeric(s.astype("string").str.extract(r"([\d.]+)")[0], errors="coerce")


def parse_torque(raw) -> tuple[float, float]:
    """Вернуть момент в Н·м и верхнюю границу оборотов без допуска +/-.

    Например, '250Nm@ 1500-2500rpm' даёт (250, 2500).
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return np.nan, np.nan
    s = str(raw).lower().replace(",", "")
    m = re.match(r"\s*([\d.]+)\s*([a-z]*)", s)
    if not m:
        return np.nan, np.nan
    value, unit = float(m.group(1)), m.group(2)
    is_kgm = unit.startswith("kgm") or (unit == "" and "(kgm" in s)
    # Some rows are labelled '(kgm@ rpm)' but carry Nm values ('145@ 4,100(kgm@ rpm)'
    # on a 1.6L sedan). No passenger car here has > 60 kgm (~590 Nm), so trust magnitude.
    if is_kgm and value > 60:
        is_kgm = False
    torque = value * KGM_TO_NM if is_kgm else value

    rest = s[m.end():]
    rest = re.sub(r"\(\s*[\d.]+\s*kgm\)", "", rest)   # '380nm(38.7kgm)@ 2500rpm'
    rest = re.sub(r"\+/-\s*[\d.]+", "", rest)         # '4000+/-500rpm'
    rpms = [float(x) for x in re.findall(r"[\d.]+", rest)]
    rpm = max(rpms) if rpms else np.nan
    if rpm > 10_000:  # '190@ 21,800(kgm@ rpm)' is a typo; no car engine here revs that high
        rpm = np.nan
    return torque, rpm


def parse_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Преобразовать строки в числа, не заполняя пропуски."""
    out = df.copy()
    for c in NUM_COLS_RAW:
        out[c] = _leading_number(out[c]).astype(float)
    parsed = out["torque"].map(parse_torque)
    out["torque"] = parsed.str[0].astype(float)
    out["max_torque_rpm"] = parsed.str[1].astype(float)
    return out


def add_brand(df: pd.DataFrame) -> pd.DataFrame:
    """Заменить название автомобиля маркой (первым словом)."""
    out = df.copy()
    out["brand"] = out["name"].str.split().str[0]
    return out.drop(columns="name")


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Добавить признаки для итоговой модели."""
    out = df.copy()
    out["age"] = 2021 - out["year"]                  # dataset is ~2020; year is linear in age
    out["age_sq"] = out["age"] ** 2
    out["log_km"] = np.log1p(out["km_driven"])
    out["log_power"] = np.log(out["max_power"].clip(lower=1))
    out["power_per_litre"] = out["max_power"] / (out["engine"] / 1000)
    out["log_torque"] = np.log(out["torque"].clip(lower=1))
    out["third_plus_owner"] = out["owner"].isin(["Third Owner", "Fourth & Above Owner"]).astype(int)
    out["seats"] = out["seats"].astype(int).astype(str)  # treated as categorical
    return out.drop(columns=["year"])
