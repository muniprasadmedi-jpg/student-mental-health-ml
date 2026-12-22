"""Central settings: data source, columns, validation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student_health_yrbs2023.csv"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

DATA_URL = ("https://raw.githubusercontent.com/list-tuple/Student_Health/"
            "main/data/student_health_yrbs2023.csv")
DATA_SHA256 = "bea209414d4d3e0201f400d3161689a70e48b35385b8900322545047cadf6999"

TARGET = "q84_poor_mental_health_frequency"
WEIGHT = "survey_weight"
GROUP = "psu"

ORDINAL = [
    "q1_age", "q3_grade_level",
    "q85_school_night_sleep_hours", "q87_self_reported_grades",
    "q80_social_media_frequency",
    "q76_days_active_60_minutes", "q77_pe_class_days", "q78_sports_teams",
    "q97_muscle_strengthening_days",
    "q75_breakfast_days", "q69_fruit_frequency", "q70_green_salad_frequency",
    "q74_soda_frequency", "q96_plain_water_frequency",
    "q103_feel_close_to_people_at_school",
]
NOMINAL = ["q2_sex", "race_ethnicity", "q24_bullied_at_school",
           "q25_electronically_bullied", "q86_usual_sleeping_place"]
FEATURES = ORDINAL + NOMINAL  # exactly the 20 inputs in the brief

N_SPLITS = 5
SEED = 42
