
# Part A - Hypothesis Testing Report

Significance level: alpha = 0.05

## Test 1: Shapiro-Wilk Normality Test

H0: Delivery times follow a normal distribution.
H1: Delivery times do not follow a normal distribution.

Clear weather sample size: 500
Clear Shapiro statistic: 0.965823
Clear p-value: 2.175e-09

Rain weather sample size: 500
Rain Shapiro statistic: 0.982344
Rain p-value: 9.232e-06

Clear group normal at alpha=0.05: False
Rain group normal at alpha=0.05: False

## Test 2: Clear vs Rain Delivery Time

H0: Delivery-time distributions are the same for clear and rainy weather.
H1: Delivery-time distributions differ between clear and rainy weather.

Selected test: Mann-Whitney U test

Clear mean delivery time: 51.5229
Rain mean delivery time: 57.4687

Test statistic: 5216525.000000
P-value: 3.270e-65

Decision: Reject H0: A statistically significant difference exists between the groups.

Business interpretation: This test checks whether delivery times differ
between clear and rainy conditions. A significant result may help
operations plan weather-related delivery capacity.

## Test 3: City-wise Delivery Time Comparison

H0: Delivery-time distributions are the same across all five cities.
H1: At least one city has a different delivery-time distribution.

### City-wise normality checks

| City      |   Sample Size |   Shapiro Statistic |     P-value | Normal   |
|:----------|--------------:|--------------------:|------------:|:---------|
| Bengaluru |           500 |            0.967306 | 4.11413e-09 | False    |
| Mumbai    |           500 |            0.975618 | 2.11193e-07 | False    |
| Delhi     |           500 |            0.972356 | 4.15117e-08 | False    |
| Hyderabad |           500 |            0.982734 | 1.17383e-05 | False    |
| Pune      |           500 |            0.960063 | 2.12222e-10 | False    |

Selected test: Kruskal-Wallis test
Test statistic: 2.993592
P-value: 5.589e-01

Decision: Fail to reject H0: Insufficient evidence of a city-wise difference.

Business interpretation: This test helps identify whether delivery
performance varies across cities.

## Test 4: Payment Mode vs Cancellation

H0: Payment mode and cancellation are independent.
H1: Payment mode and cancellation are associated.

### Observed frequencies

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected frequencies

| payment_mode   |        0 |        1 |
|:---------------|---------:|---------:|
| card           | 1810.27  | 126.731  |
| cod            | 1701.86  | 119.142  |
| upi            | 4577.54  | 320.459  |
| wallet         |  852.331 |  59.6689 |

Chi-square statistic: 182.224912
Degrees of freedom: 3
P-value: 2.917e-39

Decision: Reject H0: Payment mode and cancellation are statistically associated.

Business interpretation: A significant association can help identify
payment modes linked with different cancellation patterns.
Association does not prove causation.

## Test 5: 95% Confidence Interval for Mean Delivery Time

Sample size: 9568
Sample mean: 53.9166
Sample standard deviation: 14.5575
Standard error: 0.148825
Critical t-value: 1.960212

95% confidence interval:
(53.6249, 54.2083)

Interpretation: We are 95% confident that the population mean
delivery time lies within this calculated interval, under the
usual sampling assumptions.

## Type I and Type II Errors for Test 1

**Type I error:** Rejecting the null hypothesis when it is actually true.

In this context: Concluding that delivery times do not follow a normal distribution when they actually follow a normal distribution.

**Type II error:** Failing to reject the null hypothesis when it is false.

In this context: Concluding that delivery times follow a normal distribution when they actually do not follow a normal distribution.

## Statistical Interpretation Notes

- A p-value below 0.05 indicates statistically significant evidence
  against the null hypothesis.
- A p-value is not the probability that the null hypothesis is true.
- Failure to reject H0 does not prove that H0 is true.
- Statistical association does not establish causation.
- The normality tests use reproducible random samples of 500 observations.
