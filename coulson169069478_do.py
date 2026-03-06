
import matplotlib.pyplot as plt 
import numpy as np 
import statsmodels.api as sm 
import pandas as pd 

stata_file = pd.read_stata('EC295Assignment2.dta')
print(stata_file)



checking_ncrimes = stata_file['ncrimes'].dtype 
checking_afc = stata_file['age_first_crime'].dtype 

print(f"ncrimes: {checking_ncrimes}")
print(f"Age of first crime: {checking_afc}")

print(f"Checking number of crimes format: {stata_file['ncrimes']}")
print(f"Same thing for other: {stata_file['age_first_crime']}")

# Converting these into ints so I can properly manipulate the data 
# 9 and under gets converted into int 9 so I can use it properly 

stata_file['ncrimes'] = stata_file['ncrimes'].astype(int)

# Creating hashmap dictionairy to turn strings in proper ints 
afc_hash = {
    '9 and Younger': 9,
    10: 10,
    11: 11,
    12: 12,
    13: 13,
    14: 14,
    15: 15,
    16: 16,
    17: 17
}

# putting them back in as ints 
stata_file['age_first_crime'] = stata_file['age_first_crime'].map(afc_hash)
# Fix unmapped 9s, then cast to nullable integer (supports missing values)
stata_file.loc[stata_file['age_first_crime'] == 9, 'age_first_crime'] = 9
stata_file['age_first_crime'] = stata_file['age_first_crime'].astype('Int64')

print(f"afc: {stata_file['age_first_crime']}, {stata_file['age_first_crime'].dtype}")
print(f"ncrimes: {stata_file['ncrimes']}, {stata_file['ncrimes'].dtype}")


np.random.seed(169069478)
sub_sample = stata_file.sample(frac=0.95, replace=False)
sub_sample = sub_sample.reset_index(drop=True)



# This will be equivalent to describe 
number_of_obs, number_of_vars = sub_sample.shape 

print(f"Number of observations: {number_of_obs}")
print(f"Number of variables: {number_of_vars}")

# Names of vars
print("\n Variable names: ")
print(list(sub_sample.columns))

# Variable Types
print("\n Variable Types: ")
print(sub_sample.dtypes)


#1a) Provide a table of basic summary statistics for your data and briefly describe your findings for each variable

# ncrimes
ncrimes_desc = sub_sample['ncrimes'].describe()
ncrimes_med = sub_sample['ncrimes'].median()

# Age_first_crime
afc_desc = sub_sample['age_first_crime'].describe()
afc_median = sub_sample['age_first_crime'].median()


# fage12 
fage12_desc = sub_sample['fage12'].describe()
fage12_med = sub_sample['fage12'].median()

# years_educ
years_educ_desc = sub_sample['years_educ'].describe()
years_educ_med = sub_sample['years_educ'].median()

# some_crimes
some_crimes_desc = sub_sample['some_crimes'].describe()
some_crimes_med = sub_sample['some_crimes'].median()

# female
female_desc = sub_sample['female'].describe()
female_med = sub_sample['female'].median()

# years_crime
years_crime_desc = sub_sample['years_crime'].describe()
years_crime_med = sub_sample['years_crime'].median()

# formatting 
print("ncrimes")
print(ncrimes_desc)
print(f"Median:    {ncrimes_med:6f}")

print("age_first_crime")
print(afc_desc)
print(f"Median   {afc_median:6f}")

print("fage12")
print(fage12_desc)
print(f"Median:    {fage12_med:6f}")

print("years_educ")
print(years_educ_desc)
print(f"Median:    {years_educ_med:6f}")

print("some_crimes")
print(some_crimes_desc)
print(f"Median:    {some_crimes_med:6f}")

print("female")
print(female_desc)
print(f"Median:    {female_med:6f}")

print("years_crime")
print(years_crime_desc)
print(f"Median:    {years_crime_med:6f}")


# 1b)
Y = sub_sample['ncrimes']
X = sub_sample['years_crime']

# Adding an intercept
X = sm.add_constant(X)

res = sm.OLS(Y, X).fit(cov_type='HC1')

print(res.summary())

print(f"beta0 and beta1: \n{res.params}")


# 1c i)
Y = sub_sample['ncrimes']
X = sub_sample['years_crime']

# Adding an intercept
X = sm.add_constant(X)

res = sm.OLS(Y, X).fit()

print(res.summary())

print(f"beta0 and beta1: \n{res.params}")


# 1c ii) Hypothesis test: H0: beta1 = 55, H1: beta1 != 55, alpha = 0.05

# Under homoskedasticity (from 1c)
beta1 = res.params['years_crime']
se_homo = res.bse['years_crime']
t_homo = (beta1 - 55) / se_homo
print(f"Homoskedastic: t = ({beta1:.4f} - 55) / {se_homo:.4f} = {t_homo:.4f}")

# Under heteroskedasticity
res_robust = sm.OLS(Y, X).fit(cov_type='HC1')
se_robust = res_robust.bse['years_crime']
t_robust = (beta1 - 55) / se_robust
print(f"Robust: t = ({beta1:.4f} - 55) / {se_robust:.4f} = {t_robust:.4f}")

print(f"\nCritical value at 5% significance (two-tailed): ±1.96")
print(f"Homoskedastic: |{t_homo:.4f}| > 1.96 → {'Reject H0' if abs(t_homo) > 1.96 else 'Fail to reject H0'}")
print(f"Robust: |{t_robust:.4f}| > 1.96 → {'Reject H0' if abs(t_robust) > 1.96 else 'Fail to reject H0'}")


# 1d) Compute residuals from 1c and plot against years_crime

# Predict residuals from the homoskedastic regression (1c)
residuals = res.resid

# Scatterplot of residuals vs years_crime
plt.figure(figsize=(10, 6))
plt.scatter(sub_sample['years_crime'], residuals, alpha=0.5, s=10)
plt.xlabel('Years of Criminal Experience')
plt.ylabel('Residuals')
plt.title('Residuals vs Years of Criminal Experience')
plt.axhline(y=0, color='red', linestyle='--')
plt.show()


# 2a) ncrimes = B0 + B1*fage12 + u, robust standard errors
Y = sub_sample['ncrimes']
X = sub_sample['fage12']

X = sm.add_constant(X)

res_2a = sm.OLS(Y, X).fit(cov_type='HC1')

print(res_2a.summary())

print(f"beta0 and beta1: \n{res_2a.params}")


# 2b) Test whether effect of age of first crime on crime is statistically significant
# H0: beta1 = 0, H1: beta1 != 0, at 5% and 10% significance levels

beta1_2a = res_2a.params['fage12']
se_2a = res_2a.bse['fage12']
t_2a = beta1_2a / se_2a

print(f"t = {beta1_2a:.4f} / {se_2a:.4f} = {t_2a:.4f}")
print(f"\nAt 5% significance (two-tailed), critical value: ±1.96")
print(f"|{t_2a:.4f}| > 1.96 → {'Reject H0' if abs(t_2a) > 1.96 else 'Fail to reject H0'}")
print(f"\nAt 10% significance (two-tailed), critical value: ±1.645")
print(f"|{t_2a:.4f}| > 1.645 → {'Reject H0' if abs(t_2a) > 1.645 else 'Fail to reject H0'}")


# 2c) ncrimes = B0 + B1*female + u, robust standard errors
Y = sub_sample['ncrimes']
X = sub_sample['female']

X = sm.add_constant(X)

res_2c = sm.OLS(Y, X).fit(cov_type='HC1')

print(res_2c.summary())

print(f"beta0 and beta1: \n{res_2c.params}")


# 2d) ncrimes = B0 + B1*fage12 + B2*female + u, robust standard errors
Y = sub_sample['ncrimes']
X = sub_sample[['fage12', 'female']]

X = sm.add_constant(X)

res_2d = sm.OLS(Y, X).fit(cov_type='HC1')

print(res_2d.summary())

print(f"beta0, beta1, and beta2: \n{res_2d.params}")


# 2d ii) Compare coefficient on fage12 between 2a and 2d
print(f"fage12 coefficient in 2a (simple regression): {res_2a.params['fage12']:.4f}")
print(f"fage12 coefficient in 2d (multiple regression): {res_2d.params['fage12']:.4f}")
print(f"Difference: {res_2a.params['fage12'] - res_2d.params['fage12']:.4f}")


# 2d iii) Compare fit of model 2a vs 2d using R-squared
print(f"Model 2a (fage12 only):")
print(f"  R-squared: {res_2a.rsquared:.6f}")
print(f"  Adjusted R-squared: {res_2a.rsquared_adj:.6f}")
print(f"\nModel 2d (fage12 + female):")
print(f"  R-squared: {res_2d.rsquared:.6f}")
print(f"  Adjusted R-squared: {res_2d.rsquared_adj:.6f}")


# 3a) AR(1) model: exreturn_t = B0 + B1*exreturn_{t-1} + u_t
# Load stock returns data (no subsample)
stock_data = pd.read_stata('EC295_Stock_Returns_1931_2001.dta')
print(stock_data.head(10))
print(stock_data.shape)


# 3a) Estimate the AR(1) model
# Drop the first row since lag_exreturn is NaN
stock_clean = stock_data.dropna(subset=['lag_exreturn'])

Y_stock = stock_clean['exreturn']
X_stock = stock_clean['lag_exreturn']

X_stock = sm.add_constant(X_stock)

res_3a = sm.OLS(Y_stock, X_stock).fit()

print(res_3a.summary())

print(f"\nbeta0 and beta1: \n{res_3a.params}")


# 3b) Test H0: B1 = 0 (excess returns are unpredictable) at 1% and 5% significance
beta1_3a = res_3a.params['lag_exreturn']
se_3a = res_3a.bse['lag_exreturn']
t_3a = beta1_3a / se_3a

print(f"t = {beta1_3a:.4f} / {se_3a:.4f} = {t_3a:.4f}")
print(f"\nAt 1% significance (two-tailed), critical value: ±2.576")
print(f"|{t_3a:.4f}| > 2.576 → {'Reject H0' if abs(t_3a) > 2.576 else 'Fail to reject H0'}")
print(f"\nAt 5% significance (two-tailed), critical value: ±1.96")
print(f"|{t_3a:.4f}| > 1.96 → {'Reject H0' if abs(t_3a) > 1.96 else 'Fail to reject H0'}")


# 3c) Forecast excess return for first month of 2002
# Last month of 2001 (December 2001) exreturn
last_exreturn = stock_data[(stock_data['time'] == 2001) & (stock_data['month'] == 12)]['exreturn'].values[0]
print(f"Excess return in December 2001: {last_exreturn:.4f}")

# Forecast: exreturn_Jan2002 = B0 + B1 * exreturn_Dec2001
b0 = res_3a.params['const']
b1 = res_3a.params['lag_exreturn']
forecast = b0 + b1 * last_exreturn
print(f"Forecast: {b0:.4f} + {b1:.4f} * {last_exreturn:.4f} = {forecast:.4f}")

# Compare to actual
actual = -1.9755
print(f"\nForecast for Jan 2002: {forecast:.4f}")
print(f"Actual excess return Jan 2002: {actual}")
print(f"Forecast error: {forecast - actual:.4f}")





