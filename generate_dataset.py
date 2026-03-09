"""
Generate synthetic student performance dataset for India.
Simulates realistic patterns for ML model training.
"""

import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

# Generate 800 rows (between 500-1000)
N = 800

# Study hours: 1-12 hours per day (realistic range)
study_hours = np.random.uniform(1, 12, N)

# Attendance: 40-100% (some students skip)
attendance = np.random.uniform(40, 100, N)

# Previous exam score: 30-95 (baseline performance)
previous_score = np.random.uniform(30, 95, N)

# Assignment completion: 20-100%
assignment_rate = np.random.uniform(20, 100, N)

# Internet access: Yes/No (80% yes in urban India)
internet_access = np.random.choice(['Yes', 'No'], N, p=[0.8, 0.2])

# Parental education
parental_edu = np.random.choice(
    ['None', 'School', 'Graduate', 'Postgraduate'],
    N,
    p=[0.15, 0.35, 0.35, 0.15]
)

# Extra coaching: Yes/No (60% take coaching in India)
extra_coaching = np.random.choice(['Yes', 'No'], N, p=[0.6, 0.4])

# Sleep hours: 4-10 (important for performance)
sleep_hours = np.random.uniform(4, 10, N)

# Social media hours: 0-8
social_media = np.random.uniform(0, 8, N)

# Calculate final exam score with realistic patterns
# Base: 30-40, then add effects
base = 30 + np.random.normal(0, 5, N)

# More study hours -> higher score (strong effect)
study_effect = study_hours * 3.5

# Attendance effect (strong)
attendance_effect = attendance * 0.35

# Previous score carries forward
previous_effect = previous_score * 0.2

# Assignment completion
assignment_effect = assignment_rate * 0.15

# Internet access: +5 if Yes
internet_effect = np.where(internet_access == 'Yes', 5, 0)

# Parental education: None=0, School=2, Graduate=4, Postgraduate=6
edu_map = {'None': 0, 'School': 2, 'Graduate': 4, 'Postgraduate': 6}
parental_effect = np.array([edu_map[e] for e in parental_edu])

# Extra coaching: +3 if Yes
coaching_effect = np.where(extra_coaching == 'Yes', 3, 0)

# Sleep: optimal 7-8 hours
sleep_effect = -np.abs(sleep_hours - 7.5) * 1.5 + 5

# Social media: negative effect
social_effect = -social_media * 2.5

# Combine all effects and clip to 0-100
final_score = (
    base + study_effect + attendance_effect + previous_effect +
    assignment_effect + internet_effect + parental_effect +
    coaching_effect + sleep_effect + social_effect
)
final_score = np.clip(final_score + np.random.normal(0, 3, N), 0, 100)

# Create DataFrame
df = pd.DataFrame({
    'study_hours_per_day': np.round(study_hours, 1),
    'attendance_percentage': np.round(attendance, 1),
    'previous_exam_score': np.round(previous_score, 1),
    'assignment_completion_rate': np.round(assignment_rate, 1),
    'internet_access': internet_access,
    'parental_education_level': parental_edu,
    'extra_coaching_classes': extra_coaching,
    'sleep_hours': np.round(sleep_hours, 1),
    'social_media_hours': np.round(social_media, 1),
    'final_exam_score': np.round(final_score, 1)
})

# Save to CSV
df.to_csv('dataset.csv', index=False)
print(f"Generated dataset.csv with {len(df)} rows")
