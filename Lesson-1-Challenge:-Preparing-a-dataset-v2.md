I chose this dataset: https://www.kaggle.com/goldenoakresearch/us-acs-mortgage-equity-loans-rent-statistics

# Description and Problem
We have a rich dataset containing all the information about who owns or rents property. 

```python
import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA 

df = pd.read_csv('Google Drive/Python/real_estate_db.csv', encoding='latin-1')

df.info()
RangeIndex: 39030 entries, 0 to 39029
Data columns (total 80 columns):
UID                            39030 non-null int64
BLOCKID                        0 non-null float64
SUMLEVEL                       39030 non-null int64
COUNTYID                       39030 non-null int64
STATEID                        39030 non-null int64
state                          39030 non-null object
state_ab                       39030 non-null object
city                           39030 non-null object
place                          39030 non-null object
type                           39030 non-null object
primary                        39030 non-null object
zip_code                       39030 non-null int64
area_code                      39030 non-null int64
lat                            39030 non-null float64
lng                            39030 non-null float64
ALand                          39030 non-null int64
AWater                         39030 non-null int64
pop                            39030 non-null int64
male_pop                       39030 non-null int64
female_pop                     39030 non-null int64
rent_mean                      38568 non-null float64
rent_median                    38568 non-null float64
rent_stdev                     38568 non-null float64
rent_sample_weight             38568 non-null float64
rent_samples                   38568 non-null float64
rent_gt_10                     38567 non-null float64
rent_gt_15                     38567 non-null float64
rent_gt_20                     38567 non-null float64
rent_gt_25                     38567 non-null float64
rent_gt_30                     38567 non-null float64
rent_gt_35                     38567 non-null float64
rent_gt_40                     38567 non-null float64
rent_gt_50                     38567 non-null float64
universe_samples               39030 non-null int64
used_samples                   39030 non-null int64
hi_mean                        38640 non-null float64
hi_median                      38640 non-null float64
hi_stdev                       38640 non-null float64
hi_sample_weight               38640 non-null float64
hi_samples                     38640 non-null float64
family_mean                    38596 non-null float64
family_median                  38596 non-null float64
family_stdev                   38596 non-null float64
family_sample_weight           38596 non-null float64
family_samples                 38596 non-null float64
hc_mortgage_mean               38189 non-null float64
hc_mortgage_median             38189 non-null float64
hc_mortgage_stdev              38189 non-null float64
hc_mortgage_sample_weight      38189 non-null float64
hc_mortgage_samples            38189 non-null float64
hc_mean                        38140 non-null float64
hc_median                      38140 non-null float64
hc_stdev                       38140 non-null float64
hc_samples                     38140 non-null float64
hc_sample_weight               38140 non-null float64
home_equity_second_mortgage    38353 non-null float64
second_mortgage                38353 non-null float64
home_equity                    38353 non-null float64
debt                           38353 non-null float64
second_mortgage_cdf            38353 non-null float64
home_equity_cdf                38353 non-null float64
debt_cdf                       38353 non-null float64
hs_degree                      38755 non-null float64
hs_degree_male                 38741 non-null float64
hs_degree_female               38702 non-null float64
male_age_mean                  38757 non-null float64
male_age_median                38757 non-null float64
male_age_stdev                 38757 non-null float64
male_age_sample_weight         38757 non-null float64
male_age_samples               38757 non-null float64
female_age_mean                38728 non-null float64
female_age_median              38728 non-null float64
female_age_stdev               38728 non-null float64
female_age_sample_weight       38728 non-null float64
female_age_samples             38728 non-null float64
pct_own                        38640 non-null float64
married                        38755 non-null float64
married_snp                    38755 non-null float64
separated                      38755 non-null float64
divorced                       38755 non-null float64
```

In order to anchor the analysis we need to ask a question.  I am going to ask:

**What provides the most information about the price of rent?**

From this question, we can then throw out columns that do not contribute.

Since there is a vast amount of data here, I am going to throw out some columns, and combine others.  There are many columns which have derived data, such as mean and median, standard deviation and so on.  I am going to ignore everything except the mean, since this is just an example of feature analysis/creation. 

Here are some features I will look at:
* age male
* age female
* debt
* separation
* divorce
* marriage
* married and separated
* 1st mortgage
* equity home loan
* state
* place
* income

The first thing to do is to throw out the null values and check to make sure that each of this data is rich enough to be useful.  From the info above, we can see that most of the rows have values for each column.

# Features and Feature Creation
Let's go through each feature and then decide what to combine or remove.

## Dependent Variable: Rent
First let's start with the dependent variable, rent. 

Checking the boxplot, it looks like there is are many outliers for the higher end, perhaps unsurprisingly.  Those properties look as though they may be predictable by location... but that is what we are going to find out.

```python
fig = plt.figure(figsize=(10,8))
a1 = fig.add_subplot(221)
plt.hist(df['rent_mean'].dropna(), bins = 50)
plt.xlabel('Rent Amount')
plt.axvline(np.mean(df['rent_mean'].dropna()), color='r')
plt.ylabel('Instances of Rent')
a2 = fig.add_subplot(222)
plt.boxplot(df['rent_mean'].dropna())
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_hist_rent_v2.png)

## Independent Variable 1 & 2: Age

As expected, between male and female ages are pretty much in sync.  There are some outlier areas that have a high age and a low age.  In general, I think it a safe bet to combine these two variables.

```python
fig = plt.figure(figsize=(10,8))
a1 = fig.add_subplot(221)
plt.hist(df['male_age_mean'].dropna(), bins = 50)
plt.xlabel('Age')
plt.axvline(np.mean(df['male_age_mean'].dropna()), color='r')
plt.ylabel('Mean Male Age')
a2 = fig.add_subplot(222)
plt.boxplot(df['male_age_mean'].dropna())

a1 = fig.add_subplot(223)
plt.hist(df['female_age_mean'].dropna(), bins = 50)
plt.xlabel('Age')
plt.axvline(np.mean(df['female_age_mean'].dropna()), color='r')
plt.ylabel('Mean Female Age')
a2 = fig.add_subplot(224)
plt.boxplot(df['female_age_mean'].dropna())
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_hist_age.png)

Since males and females look to have the same distribution, we can create a new feature that is combination of male and female ages.

### Feature 1: Median Age

We would expect that this new distribution would be the same as the previous.

```python
df['age_mean'] = df[['female_age_mean', 'male_age_mean']].mean(axis=1)

fig = plt.figure(figsize=(10,8))
a1 = fig.add_subplot(221)
plt.hist(df['age_mean'].dropna(), bins = 50)
plt.xlabel('Age')
plt.axvline(np.mean(df['age_mean'].dropna()), color='r')
plt.ylabel('Mean Age')
a2 = fig.add_subplot(222)
plt.boxplot(df['male_age_mean'].dropna())
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_hist_age_combined.png)

From this we can see that the plot looks very similar with a similar distribution, so we can ignore mean age of men and women.

## Independent Variable 3: Debt

This column refers to the percentage of homes that have debt. 

```python
fig = plt.figure(figsize=(10,8))
a1 = fig.add_subplot(221)
plt.hist(df['debt'].dropna(), bins = 50)
plt.xlabel('% of homes with Debt')
plt.axvline(np.mean(df['debt'].dropna()), color='r')
plt.ylabel('Instances of Debt')
a2 = fig.add_subplot(222)
plt.boxplot(df['debt'].dropna())
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_hist_debt.png)

This looks like a rich range.  It's surprising there are areas with almost no debt, and areas that are almost completely in debt. 

Since the data is arranged by place, it would be intuitive to say that there are areas that are completely in debt or out of debt.  But does this correlate with state?  If so then it should correlate with rent if homes that have debt correlate with the price of rent.  Since we are going to look at mortgages and home equities, it may be more interesting to look at debt free homes as a feature.  We will calculate that below when we get to mortgages.

## Independent Variable 4, 5, 6, 7: Married, Separated, Divorced and Married but Separated

Since some of these are mutually exclusive and at least one is a combination, I would expect that these variables would be related and ripe to be made into a feature, or two.

```python
fig = plt.figure(figsize=(20,40))
a1 = fig.add_subplot(821)
plt.hist(df['separated'].dropna(), bins = 50)
plt.xlabel('% seperated')
plt.axvline(np.mean(df['separated'].dropna()), color='r')
plt.ylabel('#')
a2 = fig.add_subplot(822)
plt.boxplot(df['separated'].dropna())

a3 = fig.add_subplot(823)
plt.hist(df['married'].dropna(), bins = 50)
plt.xlabel('% married')
plt.axvline(np.mean(df['married'].dropna()), color='r')
plt.ylabel('#')
a4 = fig.add_subplot(824)
plt.boxplot(df['married'].dropna())

a5 = fig.add_subplot(825)
plt.hist(df['divorced'].dropna(), bins = 50)
plt.xlabel('% divorced')
plt.axvline(np.mean(df['divorced'].dropna()), color='r')
plt.ylabel('#')
a6 = fig.add_subplot(826)
plt.boxplot(df['divorced'].dropna())

a7 = fig.add_subplot(827)
plt.hist(df['married_snp'].dropna(), bins = 50)
plt.xlabel('% Married but separated')
plt.axvline(np.mean(df['married_snp'].dropna()), color='r')
plt.ylabel('#')
a8 = fig.add_subplot(828)
plt.boxplot(df['married_snp'].dropna())
```
![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_hist_married_combined_v2.png)

Not surprisingly most of the couples are married with a low number of divorces, separations.  (I ignored married but separated to avoid counting couples twice).  From these charts, it looks like it makes sense to combined separated and divorced into the same feature, especially since they have the same distribution.

### Feature 2: Post-Couple individuals

```python
df['couple_status'] = df[['separated', 'divorced']].mean(axis=1)
df['neg_married'] = 1 - df['married']
fig = plt.figure(figsize=(10,8))
a1 = fig.add_subplot(221)
plt.hist(df['couple_status'].dropna(), bins = 50, alpha=.5, label='not w/Partner')
plt.hist(df['married'].dropna(), bins = 50, alpha=.5, label='w/Partner')
plt.legend()
plt.xlabel('Couple State')
plt.ylabel('Number of States')
a2 = fig.add_subplot(222)
plt.boxplot(df['couple_status'].dropna())
```
![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_couple_state_combined_v4.png)

Here is a comparison between married and couples that are no longer couples.  These appear to be independent variables.  I am not sure that couples that are no longer couples is useful as the range is limited, but there may be a predictor for the lower range of rent here.

Also, I show that married couples and separated/non couples have different distributions, so they deserve different consideration.

### Feature 3: Never married people

To look at the never married people we would need to subtract from 1 the married people and the divorced people.  Presumably, since the number of divorced people are low, the never married people and the married people would appear to be mirror images.

```python
df['neg_married'] = 1 - df['married'] - df['divorced']
fig = plt.figure(figsize=(10,8))
a1 = fig.add_subplot(221)
plt.hist(df['couple_status'].dropna(), bins = 50, alpha=.5, label='not w/Partner')
plt.hist(df['married'].dropna(), bins = 50, alpha=.5, label='w/Partner')
plt.hist(df['neg_married'].dropna(), bins = 50, alpha=.5, label='Never Married')
plt.legend()
plt.xlabel('Single')
plt.ylabel('Instances')
a2 = fig.add_subplot(222)
plt.boxplot(df['neg_married'].dropna())
plt.xlabel('Never Married')
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_never_married.png)

For comparison I added the post-married people.  Just from seeing you can tell that these two distributions are different, although the presence of the post-married people might account for how the married people distribution is shifted to the right.  We will keep this feature.

## Independent Variable 8, 9, 10, 11: % with Mortgage, home equity, second mortgage and home equity as second mortgage

I would expect these variables to be related.  What would be really interesting as a predictor of rent is to see how many properties have some combination of the above.  What makes these variables different is that mortgage is the monthly payment of the first, which doesn't tell us how many properties have a first.  The variable "debt" however, can tell us, since a home equity line of credit can be a first, and the presence of a second presumes a first.  

```python
fig = plt.figure(figsize=(20,40))
a1 = fig.add_subplot(10,2,1)
plt.hist(df['hc_mortgage_mean'].dropna(), bins = 50)
plt.xlabel('Mortgage Cost per Month')
plt.axvline(np.mean(df['hc_mortgage_mean'].dropna()), color='r')
plt.ylabel('#')
a2 = fig.add_subplot(10,2,2)
plt.boxplot(df['hc_mortgage_mean'].dropna())

a3 = fig.add_subplot(10,2,3)
plt.hist(df['home_equity'].dropna(), bins = 50)
plt.xlabel('% with home equities')
plt.axvline(np.mean(df['home_equity'].dropna()), color='r')
plt.ylabel('#')
a4 = fig.add_subplot(10,2,4)
plt.boxplot(df['home_equity'].dropna())

a5 = fig.add_subplot(10,2,5)
plt.hist(df['second_mortgage'].dropna(), bins = 50)
plt.xlabel('% with Second Mortgage')
plt.axvline(np.mean(df['second_mortgage'].dropna()), color='r')
plt.ylabel('#')
a6 = fig.add_subplot(10,2,6)
plt.boxplot(df['second_mortgage'].dropna())

a7 = fig.add_subplot(10,2,7)
plt.hist(df['home_equity_second_mortgage'].dropna(), bins = 50)
plt.xlabel('% with home equity as second mortgage')
plt.axvline(np.mean(df['home_equity_second_mortgage'].dropna()), color='r')
plt.ylabel('#')
a8 = fig.add_subplot(10,2,8)
plt.boxplot(df['home_equity_second_mortgage'].dropna())
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_hist_mortgage_combined_v3.png)

The number of seconds and home equities is very low.  These features are not rich enough to provide us much correlation with debt, although it may correlate with the extreme outliers of rent.  We will not consider these features.

It might be worth it to find out how many debts are mortgages that are not equity lines of credit.  Equity lines of credit aren't used for purchases, so if we subtract the debt from equity and add back the second mortgages that are equities, we should get the number of properties that have a non-equity first.  There might be a correlation with non-equity firsts and rent since most likely a non-equity first would be a home that still has its purchase loan (hasn't been paid off)... since people may not make enough to pay off the loan.

Equity loans only happen after a property is paid off, so an equity-first would happen after a home is paid off and the owner encumbered the property with a loan to get a cash-out.  Owners that do this might do this in areas in which their income does not keep up with the standard of living of that area -- which may correlate with a higher rent (in general - but certainly rent higher than median income).  To find equity firsts, we should subtract equity seconds from equities.

We may also want a third feature that will correlate with the number of properties that are debt free, even though that is just 1 - properties that have debt.

Let's do all three.

### Feature 3: Non-equity First Mortgage.

Most first mortgages are probably non-equity.  So I would imagine that this curve would look alot like the debt properties.

```python
df['first_mortgage'] = df['debt'] - df['home_equity'] + df['home_equity_second_mortgage']
fig = plt.figure(figsize=(10,8))
a1 = fig.add_subplot(221)
plt.hist(df['first_mortgage'].dropna(), bins = 50, alpha=.5, label='First Mortgage, non-home equity')
plt.hist(df['debt'].dropna(), bins = 50, alpha=.5, label='Properties with Debt')

plt.xlabel('Comparison of non-equity first mtg, properties with debt')
plt.legend()
plt.ylabel('Instances')
a2 = fig.add_subplot(222)
plt.boxplot(df['first_mortgage'].dropna())
plt.xlabel('First Mortgage that are non home-equity')
```
![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_hist_first_and%20comparison_v3.png)

So these two distributions do look the same.  Since we are going to create a feature that is property that is debt free (free and clear properties) which is even more different that this, we will keep this feature.

### Feature 4: Home equity loans that are also firsts mortgages

Lets look at Equity home loans that are first mortgages.  Based on the distribution above, most likely this is going to be a very small market as the number of home equity loans is already low.

```python
#Equity First
df['equity_first'] = df['home_equity'] - df['home_equity_second_mortgage']
fig = plt.figure(figsize=(10,8))
a1 = fig.add_subplot(221)
plt.hist(df['equity_first'].dropna(), bins = 50, alpha=.5, label='Equity First')
plt.hist(df['home_equity'].dropna(), bins = 50, alpha=.5, label='Total Home Equity Loans')
plt.hist(df['first_mortgage'].dropna(), bins = 50, alpha=.5, label='First Mortgages (non equity)')
plt.xlabel('Comparison of First Mortgage, Equity Home Loan and First as Equity')
plt.legend()
plt.ylabel('#')
a2 = fig.add_subplot(222)
data_equity = [df['equity_first'].dropna(), df['home_equity'].dropna()]
plt.boxplot(data_equity)
plt.xlabel('First Mortgage as Equity Home Loan')
plt.setp(a2, xticklabels=['Equity 1st', 'All Equity'])
```
![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_equity_first_v2.png)

So it is indeed small.  There are even less home equity loans than there are non-home equity, so let us keep equity and discard homes with first mortgages that are home equity loans.

### Feature 4: Free and clear homes

This is the inverse/mirror of properties that have debt.  I am not sure how useful this feature will be since debt is already available.  If this correlates to the rental curve, it will be the inverse of the homes with debt.

```python
#Properties that are debt free
df['debt_free'] = 1 - df['debt']
fig = plt.figure(figsize=(10,8))
a1 = fig.add_subplot(221)
plt.hist(df['debt_free'].dropna(), bins = 50, alpha=.5)
plt.xlabel('Debt Free')
plt.ylabel('#')
a2 = fig.add_subplot(222)
plt.boxplot(df['debt_free'].dropna())
plt.xlabel('Debt Free')
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_hist_debt_free.png)

As stated before we will keep this as a different aspect than homes with debt because we are also keeping homes with first mortgages.

## Independent Variable 12: High School Degree

```python
fig = plt.figure(figsize=(10,8))
a1 = fig.add_subplot(221)
plt.hist(df['hs_degree'].dropna(), bins = 50)
plt.xlabel('% with HS degrees')
plt.axvline(np.mean(df['hs_degree'].dropna()), color='r')
plt.ylabel('Instances of %')
a2 = fig.add_subplot(222)
plt.boxplot(df['hs_degree'].dropna())
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_hist_hs_degree.png)

High school degrees seem skewed to one side.  Most places have them.  Rent however, is also skewed so there may be a correlation.  In a more detailed study it may be more interesting to split rent as below mean, and above mean and see if there's any correlation with high school degrees there.

To repair the skew, we are going to square root all the values.

```python
df['sqrt_hs'] = np.sqrt(df['hs_degree'])
```

## Independent Variable 13: Income

I would also expect this feature to be skewed as well.  There should be a strong correlation between this and rent, as income limits the amount of rent that can be had.

```python
fig = plt.figure(figsize=(10,8))
a1 = fig.add_subplot(221)
plt.hist(df['hi_mean'].dropna(), bins = 50)
plt.xlabel('Monthly household income')
plt.axvline(np.mean(df['hi_mean'].dropna()), color='r')
plt.ylabel('#')
a2 = fig.add_subplot(222)
plt.boxplot(df['hi_mean'].dropna())
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_hist_monthly_income_v2.png)

Rent seems very tied to income since low income limits rent.  But how whether income can predict rent is a different matter.

We are going to apply a logarithm to normalize this curve.

```python
df['log_hi'] = np.log(df['hi_mean'])
```

## Independent Variable 14: State

This is the last variable I look at.  It's categorical so I correlate it with rent.  First I show it as a barplot so we get a sense that some states are very different in income.  I then show it as a boxplot so we can see that the means are around the same area, more or less.

```python
plt.figure(figsize=(10,8))
df_long = df[['state_ab', 'rent_mean']]
df_long = pd.melt(df_long, id_vars=['state_ab'])

g = sns.FacetGrid(df_long, col="variable", size=20, aspect=1)
g = g.map(sns.barplot, "state_ab", "value", palette=sns.cubehelix_palette(8))
plt.show()

g = sns.FacetGrid(df_long, col="variable", size=20, aspect=1)
g = g.map(sns.boxplot, "state_ab", "value", palette=sns.cubehelix_palette(2))
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_barplot_state.png)

As expected, there are states that have a very high income.

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_boxplot_state.png)

Perhaps interestingly, the mean of the boxplots shows that the states within the first standard deviation are within $500 - $1500 of rent a month.  Since the mean of rent is close to $1000, this is perhaps not surprising.  What we can do is get the mean of each state, and then see if that matches the mean of rent.  If that's true and if mean variance is close to the variance of rent, this could give us an additional feature, although there is already a stateid feature in the original data.

Since this feature is difficult for me to calculate in a heat map, let's first see if the distribution of the mean of the states correlates well with the mean of rent.

#Feature Assessment

The first feature we will assess will be the mean rent by state.  To do this we can take a look at their boxplots and at their mean and variance.

From just eyeballing the boxplot above, I would assume that the mean of all the state means would also be close to the mean of all the rent.  We will look at their variance and then run an appropriate t-test to see if using state is a good measure of rent.

```python
df_state_rent = df.groupby('state')['rent_mean'].mean()
print(np.mean(df_state_rent))
print(np.mean(df['rent_mean']))
#results
984.887106755393
1054.8334637121447
```

So it looks like the results are within 6-7% of each other.  That's fairly promising.  We already know from the barplots however, that the actual variance of the states is wide.  So using only the mean of the states means that we are going to miss out on the outliers of rent.  Since 50 states is hard to see on a plot, we can show them by region.

```python
df['far_north'] = np.where((df['state_ab'].isin(['AK'])), 1, 0)
df['northwest'] = np.where((df['state_ab'].isin(['CA', 'CO', 'ID', 'MT', 'ND', 'NE', 'NV', 'OR', 'SD', 'UT', 'WA', 'WY'])), 1, 0)
df['southwest'] = np.where((df['state_ab'].isin(['AZ', 'CA', 'NM', 'NV', 'OK', 'TX'])), 1, 0)
df['southeast'] = np.where((df['state_ab'].isin(['AL', 'AR', 'DE', 'FL', 'GA', 'IL', 'KS', 'KY', 'LA', 'MD', 'MO', 'NC', 'OK', 'SC', 'TN', 'TX'])), 1, 0)
df['northeast'] = np.where((df['state_ab'].isin(['CT', 'IA', 'IL', 'IN', 'KS', 'MA', 'ME', 'MI', 'MN', 'MO', 'ND', 'NH', 'NJ', 'NY', 'OH', 'PA', 'RI', 'SD', 'VA', 'VT', 'WI', 'WV'])), 1, 0)

df['region'] = np.where((df['far_north'] == 1), "far_north", np.where((df['northwest'] ==1), "northwest", np.where((df['southwest'] == 1), "southwest", np.where((df['southeast'] == 1), "southeast", np.where((df['northeast'] == 1), "northeast", "DC")))))

plt.figure(figsize=(5,5))
df_long = df[['region', 'rent_mean']]
df_long = pd.melt(df_long, id_vars=['region'])

g = sns.FacetGrid(df_long, col="variable", size=10, aspect=1)
g = g.map(sns.barplot, "region", "value", palette=sns.cubehelix_palette(8))
plt.show()

g = sns.FacetGrid(df_long, col="variable", size=10, aspect=1)
g = g.map(sns.boxplot, "region", "value", palette=sns.cubehelix_palette(2))
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_barplot_mean_by_region.png)

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_boxplot_mean_by_region.png)

As expected the outliers are all missing, although their standard deviations look right.  How does this compare with a t-test and the variation?  I would expect the variation for the rent means to be quite high compared to the variation for the states.

```python
print(np.var(df_state_rent))
print(np.var(df['rent_mean']))
print(stats.ttest_ind(df_state_rent, df['rent_mean'].dropna(), equal_var=False))

#result
58809.609957398185
190582.8012043679
Ttest_indResult(statistic=-2.055405277838014, pvalue=0.04493340006780289)
```

Given this somewhat low p-value I think it's a good target to compare for all the other variables.

We can also do an anova test.  One way to test for this is to group the states into regions.

```python
stats.f_oneway(df['rent_mean'].dropna(), df[df['far_north'] == 1]['rent_mean'].dropna(), df[df['northwest'] == 1]['rent_mean'].dropna(), df[df['southwest'] == 1]['rent_mean'].dropna(), df[df['southeast'] == 1]['rent_mean'].dropna(), df[df['northeast'] == 1]['rent_mean'].dropna())

#results
F_onewayResult(statistic=750.6351141008367, pvalue=0.0)
```

There appears to be no relationship between the regions and the rent.

## Assessing and discarding features

To start let's first add all the features we want to look at, discarding the ones we've discussed to discard along the way.  The correlations that I expect to occur will be with first mortgage mean, income.

However, since I want to compare the p-value of states to mean to rent with each of these variables, I created a heatmap.  Then I realized that I don't know of a way to match correlation with p-value.  How does correlation work with p-value?  

I actually don't need a function to translate correlation.  Since I have a dataset I only need to match the dataset column in question with every other column.  The code is below.

```python
print(stats.ttest_ind(df_features['rent_mean'], df_features))

#results
Ttest_indResult(statistic=array([   0.    , -451.54853528, 473.51531845, 473.735969, 473.85561039,  473.65095777, -147.80076571, 473.68143378, 473.87437459, -147.80076571, 473.67151529, 456.1687573 ]), pvalue=array([1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]))
```

It looks like there are no valid p-values here.

So arranging the mean of rent is the only way to make use of state as an indicator of rent.

That's really interesting.  It suggests that arranging rent by state is actually only viable because the mean of rent is really just arranged by the place, as indicated in the documents.  So that suggests that carving up the mean into chunks geographically is random (independent) of any other variables.  It only then, makes sense in terms of politics and how the different segregations of state by industry and history are only good because the laws in states are different, making the borders of states rational.  Sometimes we forget that rational is not the same as natural.  Natural might be how people's height differ, or how prices of products distribute in a natural fashion (I am guessing).  But there isn't otherwise a relationship between the mean rent (which is really filtered by state and any other "random" processes by which rent is decided).  Whatever processes which helped determine rent certainly isn't regular enough in influence across the geography of the United States to register as even correlating much with how rent is effected in terms of the divisions of first place and then state.  Obviously whatever effects cutting places into states did not alter very strongly the distributions of rent gathered by place and gathered by state so that there still appeared a p-variance of .044...

So in terms of preparing the features for this model, there appears still needs to be more work done unless we want to guess by state.  My guesses for selective features all were off except for doing it by state, and that's obviously directly related to rent since its a value derived from values that it's supposed to be correlated to.

Prediction however, can be done through linear correlation.  We can show the correlation of the features with a heatmap.

```python
corrmat = df_features.corr()
print(corrmat)

# Set up the matplotlib figure.
f, ax = plt.subplots(figsize=(15, 10))

# Draw the heatmap using seaborn.
sns.heatmap(corrmat, vmax=.8, square=True)
plt.show()

#results
                  rent_mean   hi_mean  hs_degree  debt_free  home_equity  \
rent_mean          1.000000  0.761352   0.361233  -0.450467     0.415717   
hi_mean            0.761352  1.000000   0.589934  -0.422278     0.472222   
hs_degree          0.361233  0.589934   1.000000  -0.278383     0.359128   
debt_free         -0.450467 -0.422278  -0.278383   1.000000    -0.532463   
home_equity        0.415717  0.472222   0.359128  -0.532463     1.000000   
first_mortgage     0.319829  0.248165   0.141341  -0.920250     0.203240   
hc_mortgage_mean   0.758924  0.770999   0.337678  -0.403741     0.468002   
neg_married       -0.263698 -0.547552  -0.383902   0.091492    -0.187391   
couple_status     -0.411446 -0.483989  -0.204522   0.265209    -0.252273   
hc_mortgage_mean   0.758924  0.770999   0.337678  -0.403741     0.468002   
married            0.263698  0.547552   0.383902  -0.091492     0.187391   
age_mean           0.029099  0.174462   0.327690   0.314663     0.006902   

                  first_mortgage  hc_mortgage_mean  neg_married  \
rent_mean               0.319829          0.758924    -0.263698   
hi_mean                 0.248165          0.770999    -0.547552   
hs_degree               0.141341          0.337678    -0.383902   
debt_free              -0.920250         -0.403741     0.091492   
home_equity             0.203240          0.468002    -0.187391   
first_mortgage          1.000000          0.236444    -0.004078   
hc_mortgage_mean        0.236444          1.000000    -0.233927   
neg_married            -0.004078         -0.233927     1.000000   
couple_status          -0.176443         -0.435745     0.345628   
hc_mortgage_mean        0.236444          1.000000    -0.233927   
married                 0.004078          0.233927    -1.000000   
age_mean               -0.389187          0.075868    -0.380508   

                  couple_status  hc_mortgage_mean   married  age_mean  
rent_mean             -0.411446          0.758924  0.263698  0.029099  
hi_mean               -0.483989          0.770999  0.547552  0.174462  
hs_degree             -0.204522          0.337678  0.383902  0.327690  
debt_free              0.265209         -0.403741 -0.091492  0.314663  
home_equity           -0.252273          0.468002  0.187391  0.006902  
first_mortgage        -0.176443          0.236444  0.004078 -0.389187  
hc_mortgage_mean      -0.435745          1.000000  0.233927  0.075868  
neg_married            0.345628         -0.233927 -1.000000 -0.380508  
couple_status          1.000000         -0.435745 -0.345628  0.122237  
hc_mortgage_mean      -0.435745          1.000000  0.233927  0.075868  
married               -0.345628          0.233927  1.000000  0.380508  
age_mean               0.122237          0.075868  0.380508  1.000000 
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/lesson1_challenge_heatmap.png)

Apparently correlation values don't matter when there is no relationship between the models... of course correlation is directly related to the regression line -- and lines can be drawn anywhere.  So doing a t-test is important since the curve of the distribution means more than a scatter plot of many values that are arbitrary to each other.)