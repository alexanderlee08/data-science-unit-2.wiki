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

We have a rich dataset containing all the information about who owns or rents property.  What I am going to look at are the predictors of whether one's relationship, family or age influences whether one owns a home, or if a home having a second mortgage correlates with higher rent or not.

First thing to do is to try and see if there is any correlation on the main plots.  What I am going to ignore is the female/male difference in order to get the dataset to be more manageable.  I am also going to only look at CA and CO.

The variables I am going to focus on is the median rent, median mortgage, population size, debt, presence of a first mortgage, a second mortgage, a home equity loan, the percent with a high school degree, separted, divorced and the median ages of males and females, and the median income.

```python
# Make the scatterplot matrix
# Set the default plot aesthetics to be prettier.
sns.set_style("white")

df_c = df.loc[
    #((df['state_ab'] == 'CA') & ((df['city'] == 'Los Angeles')) | (df['city'] == 'Long Beach')),
    ((df['state_ab'] == 'CA') | (df['state_ab'] == 'CO')),
    ['state_ab', 'pop', 'hc_mortgage_mean', 'rent_mean', 'debt', 'second_mortgage', 'home_equity', 'hs_degree', 'separated', 'divorced', 'male_age_median', 'female_age_median', 'hi_mean']
]

# Declare that you want to make a scatterplot matrix.
g = sns.PairGrid(df_c.dropna(), diag_sharey=False)
# Scatterplot.
g.map_upper(plt.scatter, alpha=.5)
# Fit line summarizing the linear relationship of the two variables.
g.map_lower(sns.regplot, scatter_kws=dict(alpha=0))
# Give information about the univariate distributions of the variables.
g.map_diag(sns.kdeplot, lw=3)
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/unit2%20lesson%201%20challenge_prepare%20features_pair%20grid%20v2.png)

There's a couple pairings that look really promising.  I think combining the median age of males and females would be good.  Having a home equity and a high school degree also looks promising, as does having a.  To look at some hard numbers, we can look at a heat map.

```python
corrmat = df_c.corr()
print(corrmat)

# Set up the matplotlib figure.
f, ax = plt.subplots(figsize=(12, 9))

# Draw the heatmap using seaborn.
sns.heatmap(corrmat, vmax=.8, square=True)
plt.show()

#results
                        pop  hc_mortgage_mean  rent_mean      debt  \
pop                1.000000         -0.012327   0.071707  0.089397   
hc_mortgage_mean  -0.012327          1.000000   0.707488  0.158553   
rent_mean          0.071707          0.707488   1.000000  0.213327   
debt               0.089397          0.158553   0.213327  1.000000   
second_mortgage    0.057017         -0.016147  -0.006824  0.278230   
home_equity        0.005989          0.434784   0.370055  0.366684   
hs_degree         -0.033365          0.429679   0.494293  0.046594   
separated         -0.049332         -0.169454  -0.216458 -0.025355   
divorced          -0.136973         -0.259588  -0.278375 -0.191143   
male_age_median   -0.212725          0.380859   0.329642 -0.216398   
female_age_median -0.207425          0.323301   0.274575 -0.229699   
hi_mean            0.029898          0.759366   0.819818  0.218143   

                   second_mortgage  home_equity  hs_degree  separated  \
pop                       0.057017     0.005989  -0.033365  -0.049332   
hc_mortgage_mean         -0.016147     0.434784   0.429679  -0.169454   
rent_mean                -0.006824     0.370055   0.494293  -0.216458   
debt                      0.278230     0.366684   0.046594  -0.025355   
second_mortgage           1.000000     0.446755   0.025785   0.003802   
home_equity               0.446755     1.000000   0.364944  -0.116496   
hs_degree                 0.025785     0.364944   1.000000  -0.242220   
separated                 0.003802    -0.116496  -0.242220   1.000000   
divorced                  0.002337    -0.056300   0.157313   0.046755   
male_age_median          -0.101669     0.196768   0.502123  -0.103362   
female_age_median        -0.089999     0.175566   0.478000  -0.100092   
hi_mean                   0.006350     0.441974   0.643641  -0.269428   

                   divorced  male_age_median  female_age_median   hi_mean  
pop               -0.136973        -0.212725          -0.207425  0.029898  
hc_mortgage_mean  -0.259588         0.380859           0.323301  0.759366  
rent_mean         -0.278375         0.329642           0.274575  0.819818  
debt              -0.191143        -0.216398          -0.229699  0.218143  
second_mortgage    0.002337        -0.101669          -0.089999  0.006350  
home_equity       -0.056300         0.196768           0.175566  0.441974  
hs_degree          0.157313         0.502123           0.478000  0.643641  
separated          0.046755        -0.103362          -0.100092 -0.269428  
divorced           1.000000         0.216688           0.187003 -0.210843  
male_age_median    0.216688         1.000000           0.862147  0.482496  
female_age_median  0.187003         0.862147           1.000000  0.414387  
hi_mean           -0.210843         0.482496           0.414387  1.000000
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/unit2%20lesson%201%20challenge_prepare%20features_heat%20map%20v2.png)

There looks to be some strong correlations.  So let's create some features:
1. Male age median and female age median
2. mortgage mean and rent mean
3. high school degree and home equity
4. income mean and home equity
5. divorced, male age median and female age median
6. separated, male age median and female age median
7. high school degree, male age median and female age median
8. debt and home equity
9. income mean and rent mean
10. mortgage mean and income mean

```python
df_median_age = df_c[['male_age_median', 'female_age_median']].dropna()
df_mortgage_rent = df_c[['hc_mortgage_mean', 'rent_mean']].dropna()
df_hs_equity = df_c[['hs_degree', 'home_equity']].dropna()
df_income_equity = df_c[['hi_mean', 'home_equity']].dropna()
df_div_age = df_c[['divorced', 'male_age_median', 'female_age_median']].dropna()
df_sep_age = df_c[['separated', 'male_age_median', 'female_age_median']].dropna()
df_hs_age = df_c[['hs_degree', 'male_age_median', 'female_age_median']].dropna()
df_debt_equity = df_c[['hs_degree', 'home_equity']].dropna()
df_income_rent = df_c[['hi_mean', 'rent_mean']].dropna()
df_mort_income = df_c[['hc_mortgage_mean', 'hi_mean']].dropna()

X_median_age = StandardScaler().fit_transform(df_median_age)
X_mortgage_rent = StandardScaler().fit_transform(df_mortgage_rent)
X_hs_equity = StandardScaler().fit_transform(df_hs_equity)
X_income_equity = StandardScaler().fit_transform(df_income_equity)
X_div_age = StandardScaler().fit_transform(df_div_age)
X_sep_age = StandardScaler().fit_transform(df_sep_age)
X_hs_age = StandardScaler().fit_transform(df_hs_age)
X_debt_equity = StandardScaler().fit_transform(df_debt_equity)
X_income_rent = StandardScaler().fit_transform(df_income_rent)
X_mort_income = StandardScaler().fit_transform(df_mort_income)

sklearn2_pca = PCA(n_components=2)
sklearn3_pca = PCA(n_components=3)

median_age = sklearn2_pca.fit_transform(X_median_age)
mortgage_rent = sklearn2_pca.fit_transform(X_mortgage_rent)
hs_equity = sklearn2_pca.fit_transform(X_hs_equity)
income_equity = sklearn2_pca.fit_transform(X_income_equity)
div_age = sklearn3_pca.fit_transform(X_div_age)
sep_age = sklearn3_pca.fit_transform(X_sep_age)
hs_age = sklearn3_pca.fit_transform(X_hs_age)
debt_equity = sklearn2_pca.fit_transform(X_debt_equity)
income_rent = sklearn2_pca.fit_transform(X_income_rent)
mort_income = sklearn2_pca.fit_transform(X_mort_income)

fig = plt.figure(figsize=(10,8))
fig.subplots_adjust(hspace=.7)
a1 = fig.add_subplot(521)
a1 = plt.plot(median_age)
al = plt.title('median age')

a2 = fig.add_subplot(522)
a2 = plt.plot(mortgage_rent)
a2 = plt.title('mortgage and rent')

a3 = fig.add_subplot(523)
a3 = plt.plot(hs_equity)
a3 = plt.title('hs degree and equity')

a4 = fig.add_subplot(524)
a4 = plt.plot(income_equity)
a4 = plt.title('median income and equity loan')

a5 = fig.add_subplot(525)
a5 = plt.plot(div_age)
a5 = plt.title('divorce and median age')

a6 = fig.add_subplot(526)
a6 = plt.plot(sep_age)
a6 = plt.title('separated and median age')

a7 = fig.add_subplot(527)
a7 = plt.plot(hs_age)
a7 = plt.title('hs degree and median age')

a8 = fig.add_subplot(528)
a8 = plt.plot(debt_equity)
a8 = plt.title('debt and home equity loan')

a9 = fig.add_subplot(529)
a9 = plt.plot(income_rent)
a9 = plt.title('median income and median rent')

a10 = fig.add_subplot(5,2,10)
a10 = plt.plot(mort_income)
al0 = plt.title('median mortgage and median income')
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/unit2%20lesson%201%20sklearn.png)