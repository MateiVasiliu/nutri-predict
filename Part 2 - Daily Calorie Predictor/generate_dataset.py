import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

n = 2000
np.random.seed(42)

# data generation
age = np.random.randint(18, 70, n)
gender = np.random.choice(["Male", "Female"], n)
weight_kg = np.array([
	np.random.randint(50, 101) if g == "Female"
	else np.random.randint(60, 111)
	for g in gender
])
height_cm = np.array([
	np.random.randint(150, 196) if g == "Female"
	else np.random.randint(155, 221)
	for g in gender
])
exercise_hours_per_week = np.random.normal(3, 2, n)
exercise_hours_per_week = np.clip(exercise_hours_per_week, 0, 15)
activity_level = np.array([
	"Low" if h < 2
	else "Moderate" if h < 5
	else "High"
	for h in exercise_hours_per_week
])

# basal metabolic rate
bmr = np.array([
	(10 * w) + (6.25 * h) - (5 * a) + 5 if g == "Male"
	else (10 * w) + (6.25 * h) - (5 * a) - 161
	for w, h, a, g in zip(weight_kg, height_cm, age, gender)
])

# target variable
daily_calories = np.array([
	b * 1.2 if activity == "Low"
	else b * 1.55 if activity == "Moderate"
	else b * 1.725
	for b, activity in zip(bmr, activity_level)
])

daily_calories += np.random.normal(0, 150, n) # noise

# dataset creation
df = pd.DataFrame({
	"id": range(1, n + 1),
	"age": age,
	"gender": gender,
	"weight_kg": weight_kg,
	"height_cm": height_cm,
	"exercise_hours_per_week": exercise_hours_per_week,
	"activity_level": activity_level,
	"daily_calories": daily_calories
})

# create missing values
for col in ["age", "weight_kg", "exercise_hours_per_week"]:
	missing_ids = df.sample(frac=0.02).index
	df.loc[missing_ids, col] = np.nan

# split sets
train_df, test_df = train_test_split(df, test_size=0.25, random_state=42)

train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv", index=False)