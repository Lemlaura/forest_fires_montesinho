# **🔥 Wildfire Severity Prediction & Early-Warning Risk Modeling (Montesinho Natural Park)**

An end-to-end data science project analyzing meteorological, spatial, and Fire Weather Index (FWI) drivers of forest fires in Montesinho Natural Park, Portugal, and developing an operational early-warning classification model for forestry management.

## 📌 Executive Summary (Bottom Line)

• Exact Acreage Forecasting Is Unreliable: Across linear, AIC-selected, polynomial, and regularized regression models, weather and FWI indices alone explain less than 7% of out-of-sample variance in burned area (Test R² ≤ 0.0689, MAE ≈ 7.39–7.55 ha), as extreme fire spread depends heavily on unmeasured terrain and suppression factors.
• Risk Classification Delivers Actionable Early Warnings: Reframing the problem into binary risk classification (Large Fires > 5 ha vs. Small/Zero Fires ≤ 5 ha) using Class-Balanced Logistic Regression (ROC-AUC = 0.644) tuned to a 0.40 probability threshold detects 90% (26 of 29) of severe wildfires on unseen test data.
• Operational Strategy: Forestry teams should deploy threshold-tuned risk alerts alongside targeted spatial patrols in high-frequency park grid zones during peak late-summer months (August–September).

## 🎯 Business Objectives

1. Identify Key Fire Drivers: Quantify how weather conditions (temp, RH, wind, rain), FWI indices (FFMC, DMC, DC, ISI), and park coordinates (X, Y) influence fire size and severity.
2. Predict High-Risk Events: Compare continuous regression models against binary risk classifiers to build a reliable early-warning screening tool.
3. Deliver Actionable Recommendations: Translate statistical diagnostics and model trade-offs into resource-allocation and patrol guidelines for forestry leadership.

## 📊 Dataset & Preprocessing

• Source: Montesinho Natural Park Forest Fires Dataset (517 raw records → 513 deduplicated observations, 13 features).
• Key Data Characteristics:
	• Extreme Skewness & Zero-Inflation: Burned area ranges from 0.00 to 1,090.84 ha (skewness = 12.80), with ~48% zero-area records; transformed via np.log1p(area) (skewness = 1.22) for regression.
	• Feature Engineering: Binarized sparse rain measurements (rain_binary), grouped months into seasons and days into day_class (weekday vs. weekend), and engineered centered quadratic (temp_c_sq) and interaction (wind_temp) terms.
	• Leakage-Free Pipeline: Train/test split (80% train / 20% test: 410 / 103 rows) performed prior to StandardScaler fitting, AIC backward elimination, and feature centering.

## 🧪 Modeling & Key Results


1. Regression Phase (Predicting log1p(area))


|Model|	Test RMSE (log)|	Test MAE (log)|	Test R² (log)|	Test RMSE (ha)	|Test MAE (ha)|
|--|--|--|--|--|--|
|Mean Baseline|	1.3012|	1.1394|	-0.0135|	20.28|	7.58|
|Baseline OLS (14 vars)|	1.2743|	1.0801|	0.0279|	20.19|	7.47|
|Model 1: AIC Selected (6 vars)|	1.2880|	1.0998|	0.0070|	20.23|	7.50|
|Model 2: Poly + Interaction (16 vars)|	1.2472|	1.0558|	0.0689|	20.15|	7.39|
|RidgeCV (alpha = 31.62)|	1.2623|	1.0913|	0.0462|	20.18	|7.47|
|LassoCV (alpha = 0.0316)|	1.2900	|1.1254|	0.0039|	20.26|	7.55|

• Diagnostic Takeaways:
	• Multicollinearity: Drought Code (DC) exhibited high Variance Inflation (VIF = 9.67), which was resolved via AIC backward elimination (Model 1, F-test p = 0.0222, AIC = 1449.91) and L2 shrinkage (Ridge).
	• Residual Violations: Residual and Q–Q plots confirmed heteroscedasticity and non-normality caused by zero-inflated fire records, justifying a pivot to classification.

2. Classification Phase (Predicting Large Fires > 5 ha)

|Model|	Accuracy|	Large Fire Recall|	Large Fire Precision|	Large Fire F1|	ROC-AUC|
|--|--|--|--|--|--|
|Logistic Regression (Default 0.50)|	0.718|	0.000|	0.000|	0.000|	0.660|
|Random Forest (Default 0.50)|	0.689|	0.103|	0.333|	0.158|	0.563|
|Balanced Logistic (Threshold 0.50)|	0.602|	0.414|	0.333|	0.369|	0.644|
|Balanced Logistic (Threshold 0.40) [Selected]|	0.447|	0.897|	0.325|	0.477|	0.644|
|Balanced Random Forest (Threshold 0.40)|	0.592|	0.448|	0.333|	0.382|	0.548|

• Key Risk Drivers: Temperature (temp = 0.152), Relative Humidity (RH = 0.131), Duff Moisture Code (DMC = 0.105), Drought Code (DC = 0.104), and wind speed (wind = 0.101) ranked as the top predictors of severe fire events alongside park coordinates (X = 0.091, Y = 0.062).

## 💡 Recommendations for Forestry Leadership

1. Deploy Balanced Logistic Regression (Threshold = 0.40) as an Early-Warning Screen: Trigger crew pre-positioning and burn restrictions when predicted risk exceeds 0.40 to capture 90% of severe fires (> 5 ha).
2. Monitor temp, RH, and DMC Jointly: Issue heightened alerts on hot, low-humidity days with elevated duff dryness rather than relying on DC in isolation.
3. Target High-Risk Spatial Zones & Peak Windows: Concentrate patrols and fuel clearing in high-frequency (X, Y) grid corridors during August–September, while maintaining readiness for high-wind winter fires.
4. Expand Telemetry & Physical Data Collection: Incorporate terrain slope, fuel density, wind direction, and human proximity data—and test two-stage hurdle models—to overcome weather-only predictive limits.

## 🛠️ Tech Stack & Project Structure

• Language & Libraries: Python 3.12, pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, seaborn
• Repository Contents:
	• forestfires.csv — Raw dataset (517 records)
	• wildfire_modelling.ipynb — Full CRISP-DM analysis, diagnostics, regression, and classification notebook
	• README.md — Project overview and findings
