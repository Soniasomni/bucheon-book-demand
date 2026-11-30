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


def recent_actual(weekly_counts, title, weeks=4):
    counts = weekly_counts.loc[title].astype(float)
    if len(counts) < weeks:
        raise ValueError(f"직전 {weeks}주 기록이 부족합니다.")
    return float(counts.tail(weeks).sum())


def print_prediction_period(weekly_counts, horizon):
    last_observed = pd.Timestamp(weekly_counts.columns.max())
    period_start = last_observed + pd.Timedelta(days=7)
    period_end = period_start + pd.Timedelta(weeks=horizon) - pd.Timedelta(days=1)
    print(
        "예측 기간: "
        f"{period_start:%Y-%m-%d}~{period_end:%Y-%m-%d} ({HORIZON_LABEL})"
    )


def search_and_choose(weekly_counts, prompt):
    while True:
        query = input(prompt).strip()
        if query.lower() == "q":
            return None

        matches = find_titles(weekly_counts, query)
        if not matches:
            print("일치하는 도서를 찾지 못했습니다.")
            continue
        return choose_title(matches)


def predict_one(weekly_counts, horizon, windows, weights):
    title = search_and_choose(weekly_counts, "도서 제목의 일부를 입력하세요 (종료: q): ")
    if title is None:
        return

    prediction = predict(weekly_counts, title, horizon, windows, weights)
    print(f"선택 도서: {title}")
    print_prediction_period(weekly_counts, horizon)
    print(f"예상 대출 건수: {prediction:.1f}건")


def compare_two(weekly_counts, horizon, windows, weights):
    first = search_and_choose(weekly_counts, "첫 번째 도서 제목의 일부를 입력하세요 (종료: q): ")
    if first is None:
        return

    while True:
        second = search_and_choose(weekly_counts, "두 번째 도서 제목의 일부를 입력하세요 (종료: q): ")
        if second is None:
            return
        if second != first:
            break
        print("서로 다른 두 권을 선택해주세요.")

    print_prediction_period(weekly_counts, horizon)
    print("도서명\t\t직전 4주 실제 대출 건수\t향후 4주 예상 대출 건수\t예상 증감량")
    for title in (first, second):
        actual = recent_actual(weekly_counts, title, weeks=horizon)
        prediction = predict(weekly_counts, title, horizon, windows, weights)
        change = prediction - actual
        print(f"{title}\t{actual:.1f}건\t\t{prediction:.1f}건\t\t\t{change:+.1f}건")


def verification_periods(weekly_counts, test_start, horizon, count=6):
    periods = []
    start = pd.Timestamp(test_start)

    for index in range(count):
        period_start = start + pd.Timedelta(weeks=4 * index)
        period_weeks = [period_start + pd.Timedelta(weeks=week) for week in range(horizon)]

        if all(period_week in weekly_counts.columns for period_week in period_weeks):
            periods.append((period_start, period_weeks))

    return periods


def choose_verification_period(periods):
    print("검증 기간:")
    for number, (period_start, period_weeks) in enumerate(periods, start=1):
        period_end = period_weeks[-1] + pd.Timedelta(days=6)
        print(f"{number}. {period_start:%Y-%m-%d}~{period_end:%Y-%m-%d}")

    while True:
        selected = input("검증 기간 번호를 선택하세요: ").strip()
        if not selected.isdigit():
            print("번호를 입력해주세요.")
            continue

        index = int(selected)
        if 1 <= index <= len(periods):
            return periods[index - 1]
        print("목록에 있는 번호를 선택해주세요.")


def validate_historical(weekly_counts, test_start, horizon, windows, weights):
    title = search_and_choose(weekly_counts, "도서 제목의 일부를 입력하세요 (종료: q): ")
    if title is None:
        return

    periods = verification_periods(weekly_counts, test_start, horizon)
    if not periods:
        print("검증할 수 있는 4주 구간이 없습니다.")
        return

    period_start, period_weeks = choose_verification_period(periods)
    period_end = period_weeks[-1] + pd.Timedelta(days=6)

    history_before = weekly_counts.loc[:, weekly_counts.columns < period_start]
    prediction_raw = predict(history_before, title, horizon, windows, weights)
    actual = float(weekly_counts.loc[title, period_weeks].sum())
    absolute_error = abs(prediction_raw - actual)

    print(f"도서명: {title}")
    print(f"검증 기간: {period_start:%Y-%m-%d}~{period_end:%Y-%m-%d}")
    print(f"예상 대출 건수: {prediction_raw:.1f}건")
    print(f"같은 기간 실제 대출 건수: {actual:.1f}건")
    print(f"절대오차: {absolute_error:.1f}건")


def main():
    project = Path(__file__).resolve().parent
    model = joblib.load(project / "model.joblib")
    weekly_counts = model["weekly_counts"]
    horizon = int(model["horizon"])
    windows = tuple(model["windows"])
    weights = model["weights"]
    test_start = model["test_start"]

    while True:
        print("1. 한 권 예측")
        print("2. 두 권 비교")
        print("3. 과거 예측 검증")
        menu = input("기능을 선택하세요 (종료: q): ").strip()

        if menu.lower() == "q":
            return
        if menu == "1":
            predict_one(weekly_counts, horizon, windows, weights)
            return
        if menu == "2":
            compare_two(weekly_counts, horizon, windows, weights)
            return
        if menu == "3":
            validate_historical(weekly_counts, test_start, horizon, windows, weights)
            return
        print("1 또는 2 또는 3을 선택해주세요.")


if __name__ == "__main__":
    main()
