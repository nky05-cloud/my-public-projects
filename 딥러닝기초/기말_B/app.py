from math import isfinite

import joblib
import pandas as pd
import streamlit as st

from clean import FEATURES, ROOT


LIMITATIONS = (
    "이 모델은 가상 데이터로 학습했으므로 실제 따릉이 수요를 확인하는 데 사용할 수 없습니다.",
    "요일과 날씨 등 여섯 가지 조건만 사용하므로 지역 행사나 공휴일의 영향을 반영하지 못합니다.",
)


def validate_input(values, ranges):
    racks = values["거치대수"]
    temperature = values["기온"]
    rain = values["강수량"]
    wind = values["풍속"]
    if not all(isfinite(value) for value in (racks, temperature, rain, wind)):
        return ["모든 숫자 입력에 유한한 값을 입력해 주세요."], []
    errors = []
    if racks <= 0 or racks != int(racks):
        errors.append("거치대 수는 1 이상의 정수여야 합니다.")
    if temperature < -273.15:
        errors.append("기온은 절대영도(−273.15°C) 이상이어야 합니다.")
    if rain < 0:
        errors.append("강수량은 반드시 0mm 이상이어야 합니다.")
    if wind < 0:
        errors.append("풍속은 반드시 0m/s 이상이어야 합니다.")
    if errors:
        return errors, []
    warnings = [
        f"{column} 입력이 학습 범위({low:g}~{high:g}) 밖입니다."
        for column, (low, high) in ranges.items()
        if values[column] < low or values[column] > high
    ]
    return [], warnings


@st.cache_resource
def load_artifact():
    return joblib.load(ROOT / "results" / "model.joblib")


def main():
    st.set_page_config(page_title="따릉이 대여 수준 예측")
    st.title("따릉이 대여 수준 예측")
    st.subheader("예측의 한계")
    for limitation in LIMITATIONS:
        st.caption(limitation)

    try:
        artifact = load_artifact()
    except FileNotFoundError:
        st.error("학습 모델이 없습니다. 먼저 python train.py를 실행해 주세요.")
        return

    with st.form("prediction"):
        values = {
            "요일": st.selectbox("요일", artifact["categories"]["요일"]),
            "대여소유형": st.selectbox("대여소 유형", artifact["categories"]["대여소유형"]),
            "거치대수": st.number_input("거치대 수", value=18, step=1),
            "기온": st.number_input("기온 (°C)", value=20.0, step=0.1),
            "강수량": st.number_input("강수량 (mm)", value=0.0, step=0.1),
            "풍속": st.number_input("풍속 (m/s)", value=2.0, step=0.1),
        }
        submitted = st.form_submit_button("대여 수준 예측")

    if submitted:
        errors, warnings = validate_input(values, artifact["numeric_ranges"])
        if errors:
            for error in errors:
                st.error(error)
            return
        for warning in warnings:
            st.warning(warning)
        inputs = pd.DataFrame([values], columns=list(FEATURES))
        prediction = artifact["model"].predict(inputs)[0]
        st.success(f"예측 결과 · 대여 {prediction}")


if __name__ == "__main__":
    main()
