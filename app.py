from pathlib import Path

import joblib
import pandas as pd


HORIZON_LABEL = "향후 4주"


def find_titles(weekly_counts, query):
    query = query.strip()
    if not query:
        return []
    return [title for title in weekly_counts.index if query.lower() in str(title).lower()]


def choose_title(matches):
    print("일치하는 도서:")
    for number, title in enumerate(matches, start=1):
        print(f"{number}. {title}")

    while True:
        selected = input("도서 번호를 선택하세요: ").strip()
        if not selected.isdigit():
            print("번호를 입력해주세요.")
            continue

        index = int(selected)
        if 1 <= index <= len(matches):
            return matches[index - 1]
        print("목록에 있는 번호를 선택해주세요.")


def predict(weekly_counts, title, horizon, windows, weights):
    counts = weekly_counts.loc[title].astype(float)
    estimates = []

    for window in windows:
        if len(counts) < window:
            raise ValueError(f"예측에 필요한 {window}주 기록이 부족합니다.")
        weekly_average = counts.tail(window).mean()
        estimates.append(weekly_average * horizon)

    return float(sum(weight * estimate for weight, estimate in zip(weights, estimates)))


def main():
    project = Path(__file__).resolve().parent
    model = joblib.load(project / "model.joblib")
    weekly_counts = model["weekly_counts"]
    horizon = int(model["horizon"])
    windows = tuple(model["windows"])
    weights = model["weights"]

    while True:
        query = input("도서 제목의 일부를 입력하세요 (종료: q): ").strip()
        if query.lower() == "q":
            return

        matches = find_titles(weekly_counts, query)
        if not matches:
            print("일치하는 도서를 찾지 못했습니다.")
            continue

        title = choose_title(matches)
        prediction = predict(weekly_counts, title, horizon, windows, weights)

        last_observed = pd.Timestamp(weekly_counts.columns.max())
        period_start = last_observed + pd.Timedelta(days=7)
        period_dates = [period_start + pd.Timedelta(weeks=week) for week in range(horizon)]

        print(f"선택 도서: {title}")
        print(
            "예측 기간: "
            f"{period_dates[0]:%Y-%m-%d}부터 "
            f"{period_dates[-1]:%Y-%m-%d}까지 ({HORIZON_LABEL})"
        )
        print(f"예상 대출 건수: {prediction:.1f}건")
        return


if __name__ == "__main__":
    main()
