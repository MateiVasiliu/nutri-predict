import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("images", exist_ok=True)

def find_missing_values(df, df_type):
	total_entries = len(df)
	missing_data = df.isnull().sum()
	missing_data_pct = (missing_data / total_entries) * 100
	
	print("Missing values:")

	if df_type == "train":
		print("Train dataset:")
	else:
		print("Test dataset:")

	print(f"{str(missing_data)}")
	print(missing_data_pct.astype(str) + "%")
	print("\n\n")

def handle_missing_values(df):
	fill_data = df["water_intake_lt"].mean()
	df["water_intake_lt"].fillna(fill_data, inplace = True)
	fill_data = df["sleep_hours"].mean()
	df["sleep_hours"].fillna(fill_data, inplace = True)
	fill_data = df["body_mass_index"].mean()
	df["body_mass_index"].fillna(fill_data, inplace = True)

def describing_stats(df, df_type):
	print("Descriptive statistics:\n")

	if (df_type == "train"):
		print("Train statistics:")
	else:
		print("Test statistics:")

	print(f"{df.describe()}")
	print(f"{df.describe(include=object)}")
	print(f"{df.describe(include=bool)}")
	print(df.dtypes)
	print("\n\n")

def plot_histograms(df, df_type):
	df_hist = df.drop(columns = ["id", "gender", "smoker", "diet_type", "nutrition_quality"])
	for col in df_hist.columns:
		plt.figure(figsize=(8, 5))
		df_hist[col].hist()

		plt.title(f"Histogram - {col}")
		plt.xlabel(col)
		plt.ylabel("Frequency")
		plt.savefig(f"images/{df_type}_hist_{col}.png")
		#plt.show()
		plt.close()

def plot_countplots(df, df_type):
	categorical_cols = ["gender", "smoker", "diet_type", "nutrition_quality"]
	for col in categorical_cols:
		plt.figure(figsize=(8, 5))
		sns.countplot(data=df, x=col)
		plt.title(f"Countplot - {col}")
		plt.savefig(f"images/{df_type}_countplot_{col}.png")
		#plt.show()
		plt.close()

def detect_outliers(df, df_type):
	numerical_cols_df = df.drop(columns = ["id", "gender", "smoker", "diet_type", "nutrition_quality"])
	for col in numerical_cols_df.columns:
		plt.figure(figsize=(8, 5))
		sns.boxplot(data=df, y=col)
		plt.title(f"Boxplot - {col}")
		plt.savefig(f"images/{df_type}_boxplot_{col}.png")
		#plt.show()
		plt.close()

def plot_heatmaps(df, df_type):
	df_heatmap = df.drop(columns=["id", "gender", "diet_type"])
	corr = df_heatmap.corr()
	plt.figure(figsize=(12, 8))
	sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
	plt.title(f"Correlation Heatmap {df_type} dataset")
	plt.savefig(f"images/heatmap_{df_type}.png")
	#plt.show()
	plt.close()

def plot_violin_plots(df, df_type):
	plot_contents = df.drop(columns = ["id", "gender", "smoker", "diet_type", "nutrition_quality"])
	for col in plot_contents:
		plt.figure(figsize=(8, 5))
		sns.violinplot(data=df, x="nutrition_quality", y=col)
		plt.title(f"{col} vs nutrition_quality")
		plt.savefig(f"images/{df_type}_violinplot_{col}.png")
		#plt.show()
		plt.close()

def main():
	train_df = pd.read_csv('train.csv')
	test_df = pd.read_csv('test.csv')

	find_missing_values(train_df, "train")
	find_missing_values(test_df, "test")

	handle_missing_values(train_df)
	handle_missing_values(test_df)

	describing_stats(train_df, "train")
	describing_stats(test_df, "test")

	plot_histograms(train_df, "train")
	plot_histograms(test_df, "test")

	plot_countplots(train_df, "train")
	plot_countplots(test_df, "test")

	detect_outliers(train_df, "train")
	detect_outliers(test_df, "test")

	plot_heatmaps(train_df, "train")
	plot_heatmaps(test_df, "test")

	plot_violin_plots(train_df, "train")
	plot_violin_plots(test_df, "test")

if __name__ == "__main__":
	main()