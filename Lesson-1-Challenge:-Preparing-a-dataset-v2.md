I chose this dataset: https://www.kaggle.com/goldenoakresearch/us-acs-mortgage-equity-loans-rent-statistics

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

We have a rich dataset containing all the information about who owns or rents property. 

In order to anchor the analysis we need to ask a question.  I am going to ask:

**What provides the most information about the price of rent? **

From this question, we can then throw out columns that do not contribute.

Since there is a vast amount of data here, I am going to throw out some columns, and combine others.  There are many columns which have derived data, such as mean and median, standard deviation and so on.  For each I may 

Here are some columns I will look at:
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

## Rent
First let's start with the dependent variable, rent. 

Checking the boxplot, it looks like there is are many outliers for the higher end, perhaps unsurprisingly.  Those properties look as though they may be predictable by location.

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

## Age

As expected, between male and female ages are pretty much insync.  There are some outlier areas that have a high age and a low age.  In general, I think it a safe bet to combine these two variables.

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

The first feature we will create will be a combination of male and female ages.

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

From this we can see that the plot looks very similar.


