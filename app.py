# flask сайт
import base64
import io
import logging
import uuid
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, g, render_template, request, session

import clustering
import config
import database
import ml_models
import recommender
import sentiment
from privacy import mask_name, mask_phone

app = Flask(__name__)
app.secret_key = config.SECRET_KEY

# логи в файл
logging.basicConfig(
    filename=config.APP_LOG,
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    encoding="utf-8",
)
log = logging.getLogger("app")


def write_log(action, result=""):
    uid = session.get("user_id", "?")
    log.info(f"user_id={uid} | action={action} | result={result}")


@app.before_request
def init_user():
    # id юзера в cookie, при первом заходе генерим
    if "user_id" not in session:
        session["user_id"] = "web_" + uuid.uuid4().hex[:8]
        database.add_user(session["user_id"], "WebUser")
    g.user_id = session["user_id"]


def fig2b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def chart_ratings(df):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.hist(df["rating"], bins=range(1, 7), align="left", color="royalblue",
            edgecolor="black", alpha=0.8)
    ax.set_title("Распределение оценок")
    ax.set_xticks(range(1, 6))
    return fig2b64(fig)


def chart_timeline(df):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    daily = df.groupby(df["date"].dt.date).size()
    ax.plot(daily.index, daily.values, "b-")
    ax.set_title("Отзывы по дням")
    ax.tick_params(axis="x", rotation=45)
    return fig2b64(fig)


def chart_wordcloud(df):
    from wordcloud import WordCloud

    words = []
    for t in df["text"]:
        words.extend(sentiment.split_words(t))
    if not words:
        return None
    wc = WordCloud(width=600, height=320, background_color="white").generate_from_frequencies(Counter(words))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Облако слов")
    return fig2b64(fig)


def mask_example(df):
    if df.empty or "phone" not in df.columns:
        return None
    row = df.iloc[0]
    phone = row.get("phone") or "+79991234567"
    name = row.get("user_name") or "Клиент_1"
    return {
        "phone": phone, "phone_masked": mask_phone(phone),
        "name": name, "name_masked": mask_name(name),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    df = database.load_reviews()
    products = database.get_products()
    prediction = None

    if request.method == "POST":
        text = request.form.get("text", "").strip()
        rating = int(request.form.get("rating", 5))
        product = request.form.get("product") or (products[0] if products else "Unknown")
        if text:
            label, conf = sentiment.predict_sentiment(text)
            sent = 1 if label == "позитивный" else 0
            database.add_review(
                text=text, rating=rating, product=product,
                user_id=g.user_id, user_name="WebUser",
                phone=None, sentiment=sent,
            )
            prediction = {"label": label, "confidence": conf}
            write_log("add_review", f"{label} {conf}%")
            recommender.get_rec(refresh=True)
            df = database.load_reviews()

    try:
        recs = recommender.get_rec().recommend(g.user_id, top_n=5)
    except Exception:
        recs = []

    charts = {
        "ratings": chart_ratings(df),
        "timeline": chart_timeline(df),
        "wordcloud": chart_wordcloud(df),
    }
    write_log("view_index")
    return render_template(
        "index.html", products=products, prediction=prediction,
        recommendations=recs, charts=charts,
        total=len(df), masked_demo=mask_example(df),
    )


@app.route("/products")
def products_page():
    df = database.load_reviews()
    stats = []
    for product, sub in df.groupby("product"):
        labeled = sub[sub["sentiment"].notna()]
        pos = round(float(labeled["sentiment"].mean()) * 100, 1) if len(labeled) else None
        stats.append({
            "product": product,
            "avg_rating": round(float(sub["rating"].mean()), 2),
            "count": int(len(sub)),
            "positive_share": pos,
        })
    stats.sort(key=lambda s: s["count"], reverse=True)
    write_log("view_products")
    return render_template("products.html", stats=stats)


@app.route("/models")
def models_page():
    write_log("view_models")
    return render_template("models.html", metrics=ml_models.load_metrics(), roc=ml_models.load_roc())


@app.route("/clusters")
def clusters_page():
    write_log("view_clusters")
    return render_template("clusters.html", data=clustering.load_clusters())


@app.route("/logs", methods=["GET", "POST"])
def logs_page():
    ok = session.get("is_admin", False)
    if request.method == "POST":
        if request.form.get("password") == config.ADMIN_PASSWORD:
            session["is_admin"] = True
            ok = True
        write_log("admin_login", "ok" if ok else "fail")

    lines = []
    if ok and config.APP_LOG.exists():
        with open(config.APP_LOG, "r", encoding="utf-8") as f:
            lines = f.readlines()[-50:][::-1]
    return render_template("logs.html", authorized=ok, lines=lines)


if __name__ == "__main__":
    database.init_db()
    app.run(debug=True, port=5000)
