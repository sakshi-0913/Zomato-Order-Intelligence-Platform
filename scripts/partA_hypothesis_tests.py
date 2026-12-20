
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path


# ==================================================
# PART A - HYPOTHESIS TESTING
# ==================================================

ALPHA = 0.05
RANDOM_STATE = 42

DATA_PATH = Path("data/train_imputed.csv")
REPORT_PATH = Path("reports/partA_hypothesis_tests.md")


# --------------------------------------------------
# 1. LOAD AND VALIDATE TRAINING DATA
# --------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "data/train_imputed.csv not found. "
        "Run the Part A imputation script first."
    )

df = pd.read_csv(DATA_PATH)

required_columns = [
    "delivery_time_min",
    "weather",
    "city",
    "payment_mode",
    "cancelled"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

if df[required_columns].isna().any().any():
    raise ValueError("Required columns contain missing values.")

df["delivery_time_min"] = pd.to_numeric(
    df["delivery_time_min"],
    errors="coerce"
)

if df["delivery_time_min"].isna().any():
    raise ValueError("Invalid delivery_time_min values found.")

if (df["delivery_time_min"] <= 0).any():
    raise ValueError("Delivery times must be positive.")

df["weather"] = (
    df["weather"].astype(str).str.strip().str.lower()
)

df["city"] = (
    df["city"].astype(str).str.strip().str.title()
)

df["payment_mode"] = (
    df["payment_mode"].astype(str).str.strip().str.lower()
)

print("Training data loaded successfully!")
print("Training rows:", len(df))


# --------------------------------------------------
# 2. SHAPIRO-WILK NORMALITY TEST
# Clear vs Rain
# --------------------------------------------------

clear_data = df.loc[
    df["weather"] == "clear",
    "delivery_time_min"
]

rain_data = df.loc[
    df["weather"] == "rain",
    "delivery_time_min"
]

if len(clear_data) < 500 or len(rain_data) < 500:
    raise ValueError(
        "At least 500 observations are required "
        "for each weather group."
    )

clear_sample = clear_data.sample(
    n=500,
    random_state=RANDOM_STATE
)

rain_sample = rain_data.sample(
    n=500,
    random_state=RANDOM_STATE
)

shapiro_clear = stats.shapiro(clear_sample)
shapiro_rain = stats.shapiro(rain_sample)

clear_normal = shapiro_clear.pvalue > ALPHA
rain_normal = shapiro_rain.pvalue > ALPHA

print("\nSHAPIRO-WILK NORMALITY TEST")

print("Clear statistic:", f"{shapiro_clear.statistic:.6f}")
print("Clear p-value:", f"{shapiro_clear.pvalue:.3e}")

print("Rain statistic:", f"{shapiro_rain.statistic:.6f}")
print("Rain p-value:", f"{shapiro_rain.pvalue:.3e}")

print("Clear group normal:", clear_normal)
print("Rain group normal:", rain_normal)


# --------------------------------------------------
# 3. CLEAR VS RAIN DELIVERY TIME
# --------------------------------------------------

clear_mean = clear_data.mean()
rain_mean = rain_data.mean()

if clear_normal and rain_normal:

    test_weather = stats.ttest_ind(
        clear_data,
        rain_data,
        equal_var=False
    )

    weather_test_name = "Welch Independent Two-Sample t-test"

else:

    test_weather = stats.mannwhitneyu(
        clear_data,
        rain_data,
        alternative="two-sided"
    )

    weather_test_name = "Mann-Whitney U test"

weather_p = test_weather.pvalue

if weather_p < ALPHA:
    weather_decision = (
        "Reject H0: A statistically significant difference "
        "exists between the groups."
    )
else:
    weather_decision = (
        "Fail to reject H0: Insufficient evidence "
        "of a difference."
    )

print("\nCLEAR VS RAIN COMPARISON")

print("Selected test:", weather_test_name)
print("Clear mean:", f"{clear_mean:.4f}")
print("Rain mean:", f"{rain_mean:.4f}")
print("Statistic:", f"{test_weather.statistic:.6f}")
print("P-value:", f"{weather_p:.3e}")
print("Decision:", weather_decision)


# --------------------------------------------------
# 4. CITY-WISE DELIVERY TIME COMPARISON
# --------------------------------------------------

city_order = [
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
]

city_groups = []
city_normality_results = []

for city in city_order:

    values = df.loc[
        df["city"] == city,
        "delivery_time_min"
    ].dropna()

    if len(values) == 0:
        raise ValueError(f"No observations found for {city}.")

    city_groups.append(values)

    # Reproducible sample for normality testing
    sample = values.sample(
        n=min(500, len(values)),
        random_state=RANDOM_STATE
    )

    result = stats.shapiro(sample)

    city_normality_results.append({
        "City": city,
        "Sample Size": len(sample),
        "Shapiro Statistic": result.statistic,
        "P-value": result.pvalue,
        "Normal": result.pvalue > ALPHA
    })

city_normality_table = pd.DataFrame(
    city_normality_results
)

all_cities_normal = city_normality_table["Normal"].all()

if all_cities_normal:

    city_test = stats.f_oneway(*city_groups)
    city_test_name = "One-Way ANOVA"

else:

    city_test = stats.kruskal(*city_groups)
    city_test_name = "Kruskal-Wallis test"

city_p = city_test.pvalue

if city_p < ALPHA:
    city_decision = (
        "Reject H0: At least one city's delivery-time "
        "distribution differs."
    )
else:
    city_decision = (
        "Fail to reject H0: Insufficient evidence "
        "of a city-wise difference."
    )

print("\nCITY-WISE NORMALITY CHECK")
print(city_normality_table.to_string(index=False))

print("\nCITY-WISE COMPARISON")
print("Selected test:", city_test_name)
print("Statistic:", f"{city_test.statistic:.6f}")
print("P-value:", f"{city_p:.3e}")
print("Decision:", city_decision)


# --------------------------------------------------
# 5. CHI-SQUARE TEST
# Payment Mode vs Cancellation
# --------------------------------------------------

observed = pd.crosstab(
    df["payment_mode"],
    df["cancelled"]
)

if observed.shape != (4, 2):
    raise ValueError(
        "Expected four payment modes and two cancellation categories. "
        f"Found table shape: {observed.shape}"
    )

chi2, chi_p, chi_dof, expected = stats.chi2_contingency(
    observed
)

expected_table = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

if (expected < 5).any():
    raise ValueError(
        "Chi-square assumptions are not satisfied: "
        "an expected cell frequency is below 5."
    )

if chi_p < ALPHA:
    chi_decision = (
        "Reject H0: Payment mode and cancellation "
        "are statistically associated."
    )
else:
    chi_decision = (
        "Fail to reject H0: Insufficient evidence "
        "of an association."
    )

print("\nCHI-SQUARE TEST")

print("\nObserved frequencies:")
print(observed)

print("\nExpected frequencies:")
print(expected_table.round(3))

print("Chi-square statistic:", f"{chi2:.6f}")
print("Degrees of freedom:", chi_dof)
print("P-value:", f"{chi_p:.3e}")
print("Decision:", chi_decision)


# --------------------------------------------------
# 6. 95% CONFIDENCE INTERVAL
# MEAN DELIVERY TIME
# --------------------------------------------------

delivery_times = df["delivery_time_min"].dropna()

n = len(delivery_times)

sample_mean = delivery_times.mean()
sample_std = delivery_times.std(ddof=1)

# Calculate standard error
standard_error = sample_std / np.sqrt(n)

# Calculate critical t-value for 95% confidence
t_critical = stats.t.ppf(
    0.975,
    df=n - 1
)

# Calculate margin of error
margin_error = t_critical * standard_error

# Calculate confidence interval
ci_lower = sample_mean - margin_error
ci_upper = sample_mean + margin_error

print("\n95% CONFIDENCE INTERVAL")

print("Sample size:", n)
print("Sample mean:", f"{sample_mean:.4f}")
print("Sample standard deviation:", f"{sample_std:.4f}")
print("Standard error:", f"{standard_error:.6f}")
print("Critical t-value:", f"{t_critical:.6f}")
print("Lower limit:", f"{ci_lower:.4f}")
print("Upper limit:", f"{ci_upper:.4f}")


# --------------------------------------------------
# 7. TYPE I AND TYPE II ERRORS
# --------------------------------------------------

type1_explanation = (
    "Rejecting the null hypothesis when it is actually true."
)

type1_context = (
    "Concluding that delivery times do not follow a normal "
    "distribution when they actually follow a normal distribution."
)

type2_explanation = (
    "Failing to reject the null hypothesis when it is false."
)

type2_context = (
    "Concluding that delivery times follow a normal distribution "
    "when they actually do not follow a normal distribution."
)


# --------------------------------------------------
# 8. SAVE HYPOTHESIS TEST REPORT
# --------------------------------------------------

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

report = f"""
# Part A - Hypothesis Testing Report

Significance level: alpha = {ALPHA}

## Test 1: Shapiro-Wilk Normality Test

H0: Delivery times follow a normal distribution.
H1: Delivery times do not follow a normal distribution.

Clear weather sample size: {len(clear_sample)}
Clear Shapiro statistic: {shapiro_clear.statistic:.6f}
Clear p-value: {shapiro_clear.pvalue:.3e}

Rain weather sample size: {len(rain_sample)}
Rain Shapiro statistic: {shapiro_rain.statistic:.6f}
Rain p-value: {shapiro_rain.pvalue:.3e}

Clear group normal at alpha=0.05: {clear_normal}
Rain group normal at alpha=0.05: {rain_normal}

## Test 2: Clear vs Rain Delivery Time

H0: Delivery-time distributions are the same for clear and rainy weather.
H1: Delivery-time distributions differ between clear and rainy weather.

Selected test: {weather_test_name}

Clear mean delivery time: {clear_mean:.4f}
Rain mean delivery time: {rain_mean:.4f}

Test statistic: {test_weather.statistic:.6f}
P-value: {weather_p:.3e}

Decision: {weather_decision}

Business interpretation: This test checks whether delivery times differ
between clear and rainy conditions. A significant result may help
operations plan weather-related delivery capacity.

## Test 3: City-wise Delivery Time Comparison

H0: Delivery-time distributions are the same across all five cities.
H1: At least one city has a different delivery-time distribution.

### City-wise normality checks

{city_normality_table.to_markdown(index=False)}

Selected test: {city_test_name}
Test statistic: {city_test.statistic:.6f}
P-value: {city_p:.3e}

Decision: {city_decision}

Business interpretation: This test helps identify whether delivery
performance varies across cities.

## Test 4: Payment Mode vs Cancellation

H0: Payment mode and cancellation are independent.
H1: Payment mode and cancellation are associated.

### Observed frequencies

{observed.to_markdown()}

### Expected frequencies

{expected_table.to_markdown()}

Chi-square statistic: {chi2:.6f}
Degrees of freedom: {chi_dof}
P-value: {chi_p:.3e}

Decision: {chi_decision}

Business interpretation: A significant association can help identify
payment modes linked with different cancellation patterns.
Association does not prove causation.

## Test 5: 95% Confidence Interval for Mean Delivery Time

Sample size: {n}
Sample mean: {sample_mean:.4f}
Sample standard deviation: {sample_std:.4f}
Standard error: {standard_error:.6f}
Critical t-value: {t_critical:.6f}

95% confidence interval:
({ci_lower:.4f}, {ci_upper:.4f})

Interpretation: We are 95% confident that the population mean
delivery time lies within this calculated interval, under the
usual sampling assumptions.

## Type I and Type II Errors for Test 1

**Type I error:** {type1_explanation}

In this context: {type1_context}

**Type II error:** {type2_explanation}

In this context: {type2_context}

## Statistical Interpretation Notes

- A p-value below 0.05 indicates statistically significant evidence
  against the null hypothesis.
- A p-value is not the probability that the null hypothesis is true.
- Failure to reject H0 does not prove that H0 is true.
- Statistical association does not establish causation.
- The normality tests use reproducible random samples of 500 observations.
"""

REPORT_PATH.write_text(
    report,
    encoding="utf-8"
)

print("\nHypothesis testing completed successfully!")
print("Report saved to:", REPORT_PATH)
