So I run this regression model out of the FBI crime data in order to find the model that captures the greatest variance.

First I set up the data and transform it into integers rather than strings.  I also remove the Arson data since most of that is NaN.

```python
get_ipython().run_line_magic('matplotlib', 'inline')
import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import linear_model
import re
from scipy import stats
import statsmodels.formula.api as sm
from sklearn.naive_bayes import BernoulliNB

df = pd.read_csv("Google Drive/Python/FBIcrime.txt", skipfooter=3, skiprows=5, names=['City', 'Population', 'Violent_crime', 'Murder', 'Rape_revised', 'Rape_legacy', 'Robbery', 'Aggrevated_assault', 'Property_crime', 'Burglary', 'Larceny_theft', 'Motor_vehicle_theft', 'Arson'], engine='python')

df['Violent_crime'] = df['Violent_crime'].apply(lambda x: int(x.replace(',', '')))
df['Robbery'] = df['Robbery'].apply(lambda x: int(x.replace(',', '')))
df['Population'] = df['Population'].apply(lambda x: int(x.replace(',', '')))
df['Burglary'] = df['Burglary'].apply(lambda x: int(x.replace(',', '')))
df['Larceny_theft'] = df['Larceny_theft'].apply(lambda x: int(x.replace(',', '')))
df['Rape_legacy'] = df['Rape_legacy'].apply(lambda x: int(x.replace(',', '')))
df['Property_crime'] = df['Property_crime'].apply(lambda x: int(x.replace(',', '')))
df['Aggrevated_assault'] = df['Aggrevated_assault'].apply(lambda x: int(x.replace(',', '')))
df['Motor_vehicle_theft'] = df['Motor_vehicle_theft'].apply(lambda x: int(x.replace(',', '')))
df['Rape_revised'] = df['Rape_revised'].fillna(0)
```

From this point on, I am going to create pair features and then compare all combinations of rows to see what the highest adjusted r-square combination is.

```python
for i, row in enumerate(df.columns[2:]):
    for j, row2 in enumerate(df.columns[i:]):
        if ((row2 != 'City') & (row2 != 'Population') & (row2 != 'Arson') & (row != 'Arson') & (row2 != row) & ((not row2.startswith("x_") & (not row.startswith("x_"))))):
            string = "x_" + row + "_" + row2
            string2 = "x_" + row2 + "_" + row
            if ((string not in df.columns) & (string2 not in df.columns)):
                df[string] = df[row] * df[row2]

#import statsmodels.formula.api as sm
import statsmodels as sm


rsquared_adj = 0
highest = ""
for i, row in enumerate(df.columns[2:]):
    here = row
    x = df[row]
    for j, row2 in enumerate(df.columns[i:]):
        if ((row2 != 'City') & (row2 != 'Population') & (row2 != row)):
            here += ", " + row2
            x = sm.tools.tools.add_constant(df[row2])
            model = sm.formula.api.OLS(df['Population'], x.astype(float)).fit()
            if (model.rsquared_adj > rsquared_adj):
                    highest = here
                    rsquared_adj = model.rsquared_adj
            #print(here)
print(highest + " "  + str(rsquared_adj))

The result is:
Violent_crime, Murder, Rape_revised, Rape_legacy, Robbery, Aggrevated_assault 0.9982635288682683
```

Now we can create the model and chart the results.  None of the generated features were included.

```python
regr = linear_model.LinearRegression()
Y = df['Population'].values.reshape(-1, 1)
X = df[['Violent_crime', 'Murder', 'Rape_revised', 'Rape_legacy', 'Robbery', 'Aggrevated_assault']]
regr.fit(X, Y)

# Inspect the results.
print('\nCoefficients: \n', regr.coef_)
print('\nIntercept: \n', regr.intercept_)
print('\nR-squared:')
print(regr.score(X, Y))

import statsmodels.formula.api as sm
result = sm.ols(formula="Population ~ Violent_crime + Murder + Rape_revised + Rape_legacy + Robbery + Aggrevated_assault", data=df).fit()
print('\nR-squared:' + str(result.rsquared))
print('\nAdj R-squared:' + str(result.rsquared_adj))
```

This yields:

Coefficients: 
 [[ 2.22824975e+14 -2.22824975e+14 -4.42951375e+08 -2.22824975e+14
  -2.22824975e+14 -2.22824975e+14]]

Intercept: 
 [9885.63218391]

R-squared:
0.998855665267689

R-squared:0.9988561239621804

Adj R-squared:0.9988427842999318

This is suspiciously high.  We can see the distribution and then chart the linear regression line.

```python
predicted = regr.predict(X).ravel()
actual = df['Population']

residual = actual - predicted

plt.hist(residual)
plt.title('Residual counts')
plt.xlabel('Residual')
plt.ylabel('Count')
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Lesson4%20Challenge%20regression_plot.png)

When we look at the regression line, we see one outlier, New York City, which is by far containing the most population.  Perhaps this outlier is skewing the data.

```python
#plt.scatter(actual, predicted)
import seaborn as sns

scatter = pd.DataFrame({'actual': actual, 'predicted': predicted})
sns.lmplot(x='actual', y='predicted', data=scatter, fit_reg=True) 
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Lesson%204%20Challenge_regression_line.png)

So we can run through the same process again, this time removing New York.

The result is that more columns are included but none of the feature columns are included:

```python
Violent_crime, Murder, Rape_revised, Rape_legacy, Robbery, Aggrevated_assault, Property_crime, Burglary, Larceny_theft 0.811555617341376

Coefficients: 
 [[-3.36396660e+02 -1.05871157e+03 -1.37773123e-12 -4.70237314e+01
   3.50946992e+02  4.18391648e+02  2.72090332e+02 -3.90903508e+02
  -2.23302301e+02]]

Intercept: 
 [5121.77952118]

R-squared:
0.8729730936895566

R-squared:0.8729730936895566

Adj R-squared:0.8703501192229692
```

When charting the results, we see the same plots, but with more detail.  It looks like NYC was in fact overfitting the data.  From the regression line, we can see that there is a wider variance in all the types of crime than the first regression line showed, so NYC was indeed influencing the regression line.

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Lesson4%20Challenge_regression_plot%20no%20nyc.png)

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Challenge%204_regression_line_no%20nyc.png)