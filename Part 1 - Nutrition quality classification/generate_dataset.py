import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

n = 2000
np.random.seed(42)

# data generation
age = np.random.randint(18, 70, n)
gender = np.random.choice(["Male", "Female"], n)
diet_type = np.random.choice(["Balanced", "High-protein", "Vegetarian", "Vegan", "Fast-food-heavy"],
							 n, p = [0.45, 0.20, 0.10, 0.10, 0.15])
daily_calories = np.random.normal(2500, 500, n).astype(int)
sugar_intake_gr = np.random.normal(55, 25, n)
water_intake_lt = np.random.normal(2.0, 0.7, n)
smoker = np.random.choice([True, False], n, p=[0.25, 0.75])
fast_food_meals_per_week = np.random.poisson(2, n)
vegetable_servings_per_day = np.random.poisson(2, n)
fruit_servings_per_day = np.random.poisson(2, n)
exercise_hours_per_week = np.random.normal(3, 2, n)
sleep_hours = np.random.normal(7, 1.2, n)
body_mass_index = np.random.normal(25, 5, n)

# data clipping
sugar_intake_gr = np.clip(sugar_intake_gr, 5, 160)
water_intake_lt = np.clip(water_intake_lt, 0.5, 5)
fast_food_meals_per_week = np.clip(fast_food_meals_per_week, 0, 10)
fruit_servings_per_day = np.clip(fruit_servings_per_day, 0, 6)
vegetable_servings_per_day = np.clip(vegetable_servings_per_day, 0, 6)
exercise_hours_per_week = np.clip(exercise_hours_per_week, 0, 15)
sleep_hours = np.clip(sleep_hours, 3, 11)
body_mass_index = np.clip(body_mass_index, 16, 45)

# score formula
score = 0 - 0.03 * sugar_intake_gr - 0.9 * fast_food_meals_per_week - 0.08 * abs(daily_calories - 2200) + 1.2 * water_intake_lt + 1.1 * fruit_servings_per_day + 1.2 * vegetable_servings_per_day + 0.7 * exercise_hours_per_week + 0.6 * sleep_hours - 0.5 * abs(body_mass_index - 22)

score += np.where(diet_type == "Balanced", 4, 0)
score += np.where(diet_type == "Vegan", 3, 0)
score += np.where(diet_type == "Vegetarian", 2, 0)
score += np.where(diet_type == "High-protein", 1, 0)
score += np.where(diet_type == "Fast-food-heavy", -5, 0)
score += np.where(smoker == True, -3, 0)

score += np.random.normal(0, 3, n)

# target variabel
nutrition_quality = (score > np.percentile(score, 40)).astype(int)

# dataset generation
df = pd.DataFrame({
	"id": range(1, n + 1),
	"age": age,
	"gender": gender,
	"daily_calories": daily_calories,
	"sugar_intake_gr": sugar_intake_gr.round(1),
	"water_intake_lt": water_intake_lt.round(1),
	"smoker": smoker,
	"fast_food_meals_per_week": fast_food_meals_per_week,
	"fruit_servings_per_day": fruit_servings_per_day,
	"vegetable_servings_per_day": vegetable_servings_per_day,
	"exercise_hours_per_week": exercise_hours_per_week.round(1),
	"sleep_hours": sleep_hours.round(1),
	"body_mass_index": body_mass_index.round(1),
	"diet_type": diet_type,
	"nutrition_quality": nutrition_quality
})

# create missing values
for col in ["water_intake_lt", "sleep_hours", "body_mass_index"]:
	missing_ids = df.sample(frac=0.03, random_state=42).index
	df.loc[missing_ids, col] = np.nan

# split into 2 datasets
train_df, test_df = train_test_split(df, test_size=0.25, random_state=42, stratify=df["nutrition_quality"])

train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv", index=False)