"""Generates realistic synthetic caregiver-review data for demo purposes."""
import random
import numpy as np
import pandas as pd
from faker import Faker

fake = Faker()
random.seed(42)
np.random.seed(42)

POSITIVE_REVIEWS = [
    "Absolutely wonderful caregiver. My mother feels safe and happy.",
    "Very responsive and compassionate. Would highly recommend to anyone.",
    "Showed up on time every day, very professional and caring.",
    "Dr. Chen listened carefully and explained everything clearly. Exceptional service.",
    "The staff was empathetic and made a difficult time much easier for our family.",
    "Outstanding care provided. Patient and thorough in every interaction.",
    "Reliable and trustworthy. We are so grateful for the attentive support.",
    "Incredible patience with my elderly father. Truly a compassionate professional.",
    "Always prompt and professional. My family feels completely at ease.",
    "Great communicator, kept us informed at every step. Highly recommended.",
]

NEUTRAL_REVIEWS = [
    "Service was okay. Nothing special but got the job done.",
    "Average experience overall. Some things could be improved.",
    "Met our expectations. Professional but not particularly warm.",
    "Decent care. Could communicate better about schedule changes.",
    "Fine service. The process was a bit slow but acceptable.",
    "Not bad. Some areas to improve but generally acceptable.",
    "Standard care level. Would use again if nothing better available.",
    "Okay overall. Punctual but not very engaging with the patient.",
]

NEGATIVE_REVIEWS = [
    "Very disappointed. The caregiver was often late and unprofessional.",
    "Felt ignored and dismissed when raising concerns. Very frustrating.",
    "Poor communication and delayed responses to urgent requests.",
    "Rude and dismissive attitude. Would not recommend to anyone.",
    "Showed up unprepared multiple times. Negligent in my opinion.",
    "Did not follow care instructions. Caused unnecessary stress.",
    "Unresponsive to calls and messages. Completely unreliable.",
    "My father was left unattended for long periods. Unacceptable.",
]

PROVIDER_PROFILES = [
    ("P001", "Dr. Sarah Chen",     "Senior Caregiver",  0.95, "high"),
    ("P002", "James Okafor",       "Home Care Aide",    0.80, "high"),
    ("P003", "Maria Gonzalez",     "Nursing Assistant", 0.70, "medium"),
    ("P004", "Robert Kim",         "Care Coordinator",  0.60, "medium"),
    ("P005", "Linda Patel",        "Home Care Aide",    0.45, "low"),
    ("P006", "Thomas Wright",      "Senior Caregiver",  0.30, "low"),
    ("P007", "Aisha Johnson",      "Nursing Assistant", 0.85, "high"),
    ("P008", "Carlos Mendez",      "Care Coordinator",  0.55, "medium"),
    ("P009", "Emily Thompson",     "Home Care Aide",    0.90, "high"),
    ("P010", "David Nakamura",     "Senior Caregiver",  0.25, "low"),
]


def _pick_review(profile_quality: str) -> tuple[str, int]:
    if profile_quality == "high":
        pool = POSITIVE_REVIEWS * 6 + NEUTRAL_REVIEWS * 2 + NEGATIVE_REVIEWS
    elif profile_quality == "medium":
        pool = POSITIVE_REVIEWS * 3 + NEUTRAL_REVIEWS * 3 + NEGATIVE_REVIEWS * 2
    else:
        pool = POSITIVE_REVIEWS + NEUTRAL_REVIEWS * 2 + NEGATIVE_REVIEWS * 5
    text = random.choice(pool)
    days_ago = random.randint(1, 365)
    return text, days_ago


def generate_reviews(n_reviews_per_provider: int = 30) -> pd.DataFrame:
    rows = []
    for pid, name, role, resp_rate, quality in PROVIDER_PROFILES:
        for _ in range(n_reviews_per_provider):
            text, days_ago = _pick_review(quality)
            reviewer = fake.name()
            rows.append({
                "provider_id": pid,
                "provider_name": name,
                "role": role,
                "response_rate": resp_rate,
                "text": text,
                "reviewer": reviewer,
                "days_ago": days_ago,
                "date": pd.Timestamp.now() - pd.Timedelta(days=days_ago),
            })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def generate_time_series(provider_id: str, days: int = 90) -> pd.DataFrame:
    profile = next((p for p in PROVIDER_PROFILES if p[0] == provider_id), PROVIDER_PROFILES[0])
    quality = profile[4]
    rows = []
    for d in range(days, 0, -1):
        text, _ = _pick_review(quality)
        rows.append({"date": pd.Timestamp.now() - pd.Timedelta(days=d), "text": text})
    return pd.DataFrame(rows)
