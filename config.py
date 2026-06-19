# настройки проекта, пути к файлам
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# данные
RAW_CSV = BASE_DIR / "Hotel_Reviews.csv"
DB_PATH = BASE_DIR / "reviews.db"
SAMPLE_SIZE = 5000       # сколько строк брать из csv
RANDOM_STATE = 42

# пороги для sentiment (в csv оценка 1-10)
POSITIVE_SCORE = 8       # >= 8 -> позитив
NEGATIVE_SCORE = 5       # <= 5 -> негатив, между - нейтралка

# папки и файлы
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
STATIC_DIR = BASE_DIR / "static"
REPORT_PATH = BASE_DIR / "student_report.png"
APP_LOG = LOGS_DIR / "app.log"

EMBEDDINGS_CACHE = MODELS_DIR / "embeddings.npy"
EMBEDDINGS_IDS = MODELS_DIR / "embeddings_ids.npy"
TFIDF_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_sentiment_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
ROC_DATA_PATH = MODELS_DIR / "roc_data.json"
CLUSTERS_PATH = MODELS_DIR / "clusters.json"

SBERT_MODEL = "all-MiniLM-L6-v2"   # модель для эмбеддингов

SECRET_KEY = "hotel-reviews-secret"
ADMIN_PASSWORD = "admin"           # пароль для страницы логов

for _d in (MODELS_DIR, LOGS_DIR, STATIC_DIR):
    _d.mkdir(exist_ok=True)
