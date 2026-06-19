# загрузка Hotel_Reviews.csv и заливка в sqlite
# отель = товар, оценка 1-10 переводим в 1-5
import numpy as np
import pandas as pd

import config
import database


def fake_phones(rng, n):
    # в csv телефонов нет, генерим сами для блока про пдн
    prefix = rng.integers(900, 1000, size=n)
    body = rng.integers(1_000_000, 10_000_000, size=n)
    return np.array([f"+7{p}{b}" for p, b in zip(prefix, body)])


def load_and_clean(sample_size=config.SAMPLE_SIZE, random_state=config.RANDOM_STATE):
    usecols = [
        "Hotel_Name", "Review_Date", "Reviewer_Score",
        "Positive_Review", "Negative_Review", "Reviewer_Nationality",
        "Total_Number_of_Reviews_Reviewer_Has_Given",
    ]
    raw = pd.read_csv(config.RAW_CSV, usecols=usecols)

    if sample_size and sample_size < len(raw):
        raw = raw.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    pos = raw["Positive_Review"].fillna("").str.replace("No Positive", "", regex=False)
    neg = raw["Negative_Review"].fillna("").str.replace("No Negative", "", regex=False)
    text = (pos.str.strip() + " " + neg.str.strip()).str.strip()

    df = pd.DataFrame()
    df["text"] = text
    df["rating"] = (raw["Reviewer_Score"] / 2).round().clip(1, 5).astype(int)
    df["product"] = raw["Hotel_Name"].str.strip()
    df["date"] = pd.to_datetime(raw["Review_Date"], format="%m/%d/%Y", errors="coerce")

    # user_id придумываем из национальности + сколько отзывов у чела
    uid = raw.groupby(
        ["Reviewer_Nationality", "Total_Number_of_Reviews_Reviewer_Has_Given"],
        dropna=False,
    ).ngroup()
    df["user_id"] = uid.astype(str)
    df["user_name"] = "Клиент_" + df["user_id"]

    rng = np.random.default_rng(random_state)
    df["phone"] = fake_phones(rng, len(df))

    score = raw["Reviewer_Score"]
    df["sentiment"] = np.where(
        score >= config.POSITIVE_SCORE, 1,
        np.where(score <= config.NEGATIVE_SCORE, 0, np.nan),
    )

    df = df[df["text"].str.len() > 0].copy()
    df = df.dropna(subset=["date"]).reset_index(drop=True)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df


def main():
    print("грузим csv...")
    df = load_and_clean()
    print(f"получилось {len(df)} отзывов, отелей: {df['product'].nunique()}, юзеров: {df['user_id'].nunique()}")

    database.init_db()
    with database.db_conn() as conn:
        conn.execute("DELETE FROM reviews")
    database.insert_many(df)

    with database.db_conn() as conn:
        users = df[["user_id", "user_name"]].drop_duplicates()
        conn.executemany(
            "INSERT OR IGNORE INTO users (user_id, user_name) VALUES (?, ?)",
            users.itertuples(index=False, name=None),
        )

    print(f"готово, в базе {database.count_reviews()} записей")


if __name__ == "__main__":
    main()
