from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_error, r2_score


WINDOWS = (1, 4, 8)
HORIZON = 4
WARMUP = 26


def read_weekly_counts(directory):
    """도서관별 원본 CSV를 도서명별 주간 대출 건수로 집계한다."""
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise FileNotFoundError("data/raw에서 CSV 파일을 찾을 수 없습니다.")

    seen = set()
    parts = []
    first_day = None
    last_day = None

    for path in files:
        print(f"읽는 중: {path.name}", flush=True)
        chunks = pd.read_csv(
            path,
            encoding="cp949",
            dtype=str,
            keep_default_na=False,
            chunksize=80000,
        )
        for rows in chunks:
            # 모든 열이 같은 중복 행을 파일 간에도 한 번만 센다.
            hashes = pd.util.hash_pandas_object(rows, index=False)
            fresh = ~hashes.duplicated() & ~hashes.map(seen.__contains__)
            seen.update(hashes.unique().tolist())
            rows = rows.loc[fresh]

            titles = rows["도서명"].str.strip()
            dates = pd.to_datetime(
                rows["대출일시"], format="mixed", errors="coerce"
            )
            valid = titles.ne("") & dates.notna()
            dates = dates[valid]
            if dates.empty:
                continue

            earliest = dates.min()
            latest = dates.max()
            first_day = earliest if first_day is None else min(first_day, earliest)
            last_day = latest if last_day is None else max(last_day, latest)

            week_start = dates.dt.to_period("W-SUN").dt.start_time
            loans = pd.DataFrame({"title": titles[valid], "week": week_start})
            parts.append(loans.groupby(["title", "week"]).size())

    if not parts:
        raise ValueError("도서명과 대출일시가 모두 유효한 기록이 없습니다.")

    counts = pd.concat(parts).groupby(level=["title", "week"]).sum()
    # 월요일부터 일요일까지 모두 관측 범위에 들어오는 주만 사용한다.
    weeks = pd.date_range(
        first_day.normalize(),
        last_day.normalize() - pd.Timedelta(days=6),
        freq="W-MON",
    )
    return counts, weeks


def make_samples(history, starts):
    """각 예측 시점 이전의 기록으로 입력을, 이후 4주 합계로 정답을 만든다."""
    features = []
    targets = []
    for start in starts:
        estimates = [
            history[:, start - window:start].mean(axis=1) * HORIZON
            for window in WINDOWS
        ]
        features.append(np.column_stack(estimates))
        targets.append(history[:, start:start + HORIZON].sum(axis=1))
    return np.vstack(features), np.concatenate(targets)


def main():
    project = Path(__file__).resolve().parent
    counts, weeks = read_weekly_counts(project / "data" / "raw")
    split = int(len(weeks) * 0.8)

    # 인기 도서 선정에도 학습 기간의 기록만 사용한다.
    past = counts[counts.index.get_level_values("week").isin(weeks[:split])]
    top_titles = past.groupby(level="title").sum().nlargest(100).index
    selected = counts[counts.index.get_level_values("title").isin(top_titles)]
    weekly = selected.unstack(fill_value=0).reindex(columns=weeks, fill_value=0)
    history = weekly.to_numpy()

    x_train, y_train = make_samples(history, range(WARMUP, split - HORIZON + 1))
    # 평가 대상인 미래 4주 구간끼리 겹치지 않도록 4주씩 이동한다.
    x_test, y_test = make_samples(
        history, range(split, len(weeks) - HORIZON + 1, HORIZON)
    )

    # 세 추정치의 가중치를 학습한다. 가중치는 0 이상이고 합은 1이다.
    fit = minimize(
        lambda weights: np.mean((x_train @ weights - y_train) ** 2),
        np.full(len(WINDOWS), 1 / len(WINDOWS)),
        bounds=[(0, 1)] * len(WINDOWS),
        constraints=[{"type": "eq", "fun": lambda weights: weights.sum() - 1}],
        method="SLSQP",
        tol=1e-10,
    )
    if not fit.success:
        raise RuntimeError(f"가중치 학습 실패: {fit.message}")

    predictions = {
        "지난주": x_test[:, 0],
        "4주 평균": x_test[:, 1],
        "8주 평균": x_test[:, 2],
        "가중 회귀": x_test @ fit.x,
    }
    for name, predicted in predictions.items():
        score = r2_score(y_test, predicted)
        error = mean_absolute_error(y_test, predicted)
        print(f"{name}: R²={score:.4f}, MAE={error:.3f}건")

    joblib.dump(
        {
            "weights": fit.x,
            "windows": WINDOWS,
            "horizon": HORIZON,
            "weekly_counts": weekly,
            "test_start": weeks[split],
        },
        project / "model.joblib",
    )
    print(f"평가 {len(y_test)}건 | model.joblib 저장 완료")


if __name__ == "__main__":
    main()