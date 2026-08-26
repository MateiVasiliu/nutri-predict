# Part 2 - Daily Calories Predictor

## 1. Introduction
The subject of this project is to train a simple machine learning model to predict, with an accepted treshold, the daily calories a person needs in order to live healthy.

The method used is **linear regression**, and given some physical and activity-related information, the app should estimate the calorie requirements/day for a person.

The project is organized into multiple files:
*   `generate_dataset.py` - synthetically generates and splits the dataset into `train.csv` and `test.csv` 
*   `exploratory_data_analysis.py` - creates all the EDA tasks, generates all graphs, plots, tables and prints missing values and statistics information. Plots are not showed as they are not printed there, but they are included (`plt.show()` can be uncommented if needed)
*   `train_model_gui.py` - contains the code for the model training and also the Gradio graphical interface to be generated when running (public URL provided and easily accessible).
*   `train.csv`, `test.csv` - the two split model datasets
*   `/Images` folder where all plots and output-printed info are showed. Only some are inserted in this `README.pdf` documentation.

## 2. The dataset
The dataset is syntethically generated using `numpy` and contains physical details about people and their activity (exercise hours that dictate how active a person is).

The final result is calculated using BMR-based calculations. Some missing data and a random noise was added so that the results seem realistic and quite balanced and the training flows smoothly.

## 3. Exploratory Dataset Analysis

In the following EDA, some techincal aspects and overall model performance are discussed.

### 3.1. Histograms, boxplots and scatterplots

<p float="left">
  <img src="./Images/train_hist_daily_calories.png" width="45%">
  <img src="./Images/train_hist_age.png" width="45%">
</p>

The histograms highlight the fact that variables generated with `np.random.normal` create a graph almost fitting the Gaussian Curve specific for the normal distribution and the `randint` creating values with various frequency.

<p float="left">
  <img src="./Images/train_scatterplot_weight_kg.png" width="45%">
  <img src="./Images/train_scatterplot_exercise_hours_per_week.png" width="45%">
</p>

<p float="left">
  <img src="./Images/train_scatterplot_height_cm.png" width="45%">
  <img src="./Images/train_scatterplot_age.png" width="45%">
</p>

The scatterplots show a linear-like ascending trend for weight, height and exercise hours with respect to daily calories, meaning that as a person is taller, weighs more or exercises more, the calorie requirements tend to increase. For age however, an uniform trend is observed with values quite varied and a slight descending trend - as person gets older, their calorie intake should slowly decrease. 

<p float="center">
  <img src="./Images/heatmap_train.png" width="45%">
</p>

The heatmap shows moderate positive correlations between the target variable (daily calories) and weight, height and exercise hours, whereas with the age variable, it has a weaker negative correlation.

The input variables are not strongly correlated with each other, meaning that each one can provide different information for predicting daily calorie requirements.

<p float="center">
  <img src="./Images/error_plot.png" width="45%">
</p>

### 3.2. The model and its performance
The model used is `LinearRegression` (the target is fitted using a linear combination of the input variables), as `daily_calories`, the target variable is countinuous and numerical, so it performs great on a prediction problem, rather than assigning a class.

### 3.2.1 Performance scores:
| Score | Value | Explanation |
--------- | -------- | ---------
R<sup>2</sup> | 0.9102 (91.02%) | ~91% of the variance in daily calorie requirements is explained by the model |
MAE | 129.76 (kcal) | predictions differ from actual values by ~130 kcal |
RMSE | 162.52 (kcal) | larger errors are penalized stronger, therefore this score is higher |

## 4. Gradio GUI
The Gradio GUI gives the user the possibility to insert information in all fields of the dataset, with *insert* and *dropdown* fields to fill in.

<p align="center">
  <img src="./Images/gradio gui.png" width="80%">
</p>

## 5. Usage
The code is available in this repository, and runnable as follows:

### 1. Create the virtual environment
For Linux, WSL, macOS:
```bash
python3 -m venv venv
source venv/bin/activate
```

For Windows:
```powershell
.\venv\Scripts\activate
```

### 2. Install the required dependencies
**You will need to have the virtual environment `venv` activated from now on.*

You can do this manually:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn gradio
```
or by using the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

### 3. Generate the datasets
```bash
python generate_dataset.py
```

This will automatically create `train.csv` and `test.csv`. The files in this repository are an example and were used for determining metrics and performance.

### 4. Run the EDA
```bash
python exploratory_dataset_analysis.py
```

This performs the data preprocessing and generates all plots in the `images/` folder. You can uncomment `plt.show()` if you want any of the plots shown in the console.

### 5. Train the model and launch the interface
```bash
python train_model_gui.py
```

This trains the model using `train.csv`, evaluates it on `test.csv`, displays the performance metrics and generates some plots in the `images/` folder.

Finally, the Gradio interface is generated and a URL appears in the console. To access the GUI in browser, `Ctrl+Click` and a tab should open for you to insert all required info and use the app.