import os
from pathlib import Path
from dotenv import load_dotenv

# Base Directory
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from .env if present
load_dotenv(dotenv_path=BASE_DIR / ".env")

# Environment & API Settings
APP_ENV = os.getenv("APP_ENV", "development")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

# Data File Paths
DATA_DIR = BASE_DIR / os.getenv("DATA_DIR", "data")
PROGRAMS_FILE = DATA_DIR / "programs.csv"
PROGRAMS_LOWER_FALLBACK_FILE = DATA_DIR / "Programs.csv"
STUDENTS_FILE = DATA_DIR / "students.csv"
# Fallback support if students file is named students_data.csv
STUDENTS_DATA_FALLBACK_FILE = DATA_DIR / "students_data.csv"
LOGS_DIR = BASE_DIR / os.getenv("LOGS_DIR", "logs")
RECOMMENDATION_LOG_FILE = LOGS_DIR / "recommendations.jsonl"

# Recommendation System Default Configurations
MIN_COMPLETION_PERCENTAGE = float(os.getenv("MIN_COMPLETION_PERCENTAGE", "80.0"))

RECOMMENDATION_CONFIG = {
    # Default number of program recommendations to return
    "top_k": 3,
    # Minimum completion percentage required for in_progress students to be eligible for next recommendations
    "min_completion_threshold": MIN_COMPLETION_PERCENTAGE,
    # Minimum total score (0-100) to include a recommendation; below this -> excluded / "no strong match"
    "min_score_threshold": 40.0,
    # At most 2 programs of the same career_track in top 3
    "max_same_track_in_top_3": 2,
    # Eligible student enrollment statuses
    "eligible_statuses": ["completed", "in_progress"],
    # Disqualified student enrollment statuses
    "excluded_statuses": ["withdrawn"],
    # Active scoring weights live in versioned config/weights.yaml (mirrored here for defaults)
    "weights": {
        "function_fit": 30,
        "complement_and_novelty": 25,
        "seniority_and_experience": 20,
        "level_step": 15,
        "goal_and_industry": 10,
    },
    # AI Explanation settings
    "ai_explanation": {
        "enabled": True,
        "temperature": 0.2,
        "max_tokens": 500,
    },
}

