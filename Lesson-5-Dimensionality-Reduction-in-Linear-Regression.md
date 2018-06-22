To be honest I am not sure what I am supposed to see.  I do find it very strange that at higher components, we get less accurate with how our partial squares are fitted.

```python
import math
import warnings

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import linear_model
from sklearn.cross_decomposition import PLSRegression

%matplotlib inline
sns.set_style('white')

# Suppress annoying harmless error.
warnings.filterwarnings(
    action="ignore",
    module="scipy",
    message="^internal gelsd"
)
# Number of datapoints in outcome.
n = 10000

# Number of features.
p = 100

# Create random normally distributed data for parameters.
X = np.random.normal(size=n * p).reshape((n, p))

# Create normally distributed outcome related to parameters but with noise.
y = X[:, 0] + 2 * X[:, 2] + np.random.normal(size=n * 1) + 15



# Check out correlations. First column is the outcome.
f, ax = plt.subplots(figsize=(12, 9))
corrmat = pd.DataFrame(np.insert(X, 0, y, axis=1)).corr()

# Draw the heatmap using seaborn.
sns.heatmap(corrmat, vmax=.8, square=True)
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Lesson%205%20PLSR_heatmap.png)

```python
# Fit a linear model with all 10 features.
regr = linear_model.LinearRegression()
regr.fit(X, y)

# Save predicted values.
Y_pred = regr.predict(X)
print('R-squared regression:', regr.score(X, y))

# Fit a linear model using Partial Least Squares Regression.
# Reduce feature space to 3 dimensions.
pls1 = PLSRegression(n_components=3)

# Reduce X to R(X) and regress on y.
pls1.fit(X, y)

# Save predicted values.
Y_PLS_pred = pls1.predict(X)
print('R-squared PLSR:', pls1.score(X, y))

# Compare the predictions of the two models
plt.scatter(Y_pred,Y_PLS_pred) 
plt.xlabel('Predicted by original 10 features')
plt.ylabel('Predicted by 3 features')
plt.title('Comparing LR and PLSR predictions')
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Lesson5%20PLSR_3%20components.png)

What happens below is that I then iterate between 1 to 100 components and then chart the accuracy.

```python
rsquared = list()
for i in range(1, 100):
    pls2 = PLSRegression(n_components=i)
    pls2.fit(X, y)
    
    # Save predicted values.
    Y_PLS_pred = pls2.predict(X)
    print('for ' + str(i) + ' R-squared PLSR: ' + str(pls2.score(X, y)))
    rsquared.append(pls2.score(X, y))

#results:
for 1 R-squared PLSR: 0.8328994051700478
for 2 R-squared PLSR: 0.8408462869279967
for 3 R-squared PLSR: 0.8409207665626331
for 4 R-squared PLSR: 0.8409214524434003
for 5 R-squared PLSR: 0.8409214597867141
for 6 R-squared PLSR: 0.8409214598505883
for 7 R-squared PLSR: 0.8409214598511814
for 8 R-squared PLSR: 0.8409214598511867
for 9 R-squared PLSR: 0.8409214598511867
for 10 R-squared PLSR: 0.8409214598511867
for 11 R-squared PLSR: 0.8409214598511867
for 12 R-squared PLSR: 0.8409214598511867
for 13 R-squared PLSR: 0.8409214598511867
for 14 R-squared PLSR: 0.8409214598511867
for 15 R-squared PLSR: 0.8409214598511867
for 16 R-squared PLSR: 0.8409214598511867
for 17 R-squared PLSR: 0.8409214598511867
for 18 R-squared PLSR: 0.8409214598511867
for 19 R-squared PLSR: 0.8409214598511867
for 20 R-squared PLSR: 0.8409214598511867
for 21 R-squared PLSR: 0.8409214598511867
for 22 R-squared PLSR: 0.8409214598511867
for 23 R-squared PLSR: 0.8409214598511867
for 24 R-squared PLSR: 0.8409214598511867
for 25 R-squared PLSR: 0.8409214598511867
for 26 R-squared PLSR: 0.8409214598511867
for 27 R-squared PLSR: 0.8409214598511867
for 28 R-squared PLSR: 0.8409214598511867
for 29 R-squared PLSR: 0.8409214598511867
for 30 R-squared PLSR: 0.8409214598511867
for 31 R-squared PLSR: 0.8409214598511867
for 32 R-squared PLSR: 0.8409214598511867
for 33 R-squared PLSR: 0.8409214598511867
for 34 R-squared PLSR: 0.8409214598511867
for 35 R-squared PLSR: 0.8409214598511867
for 36 R-squared PLSR: 0.8409214598511867
for 37 R-squared PLSR: 0.8409214598511867
for 38 R-squared PLSR: 0.8409214598511867
for 39 R-squared PLSR: 0.8409214598511867
for 40 R-squared PLSR: 0.8409214598511867
for 41 R-squared PLSR: 0.8409214598511867
for 42 R-squared PLSR: 0.8409214598511867
for 43 R-squared PLSR: 0.8409214598511867
for 44 R-squared PLSR: 0.8409214598511867
for 45 R-squared PLSR: 0.8409214598511867
for 46 R-squared PLSR: 0.8409214598511867
for 47 R-squared PLSR: 0.8409214598511867
for 48 R-squared PLSR: 0.8409214598511867
for 49 R-squared PLSR: 0.8409214598511867
for 50 R-squared PLSR: 0.8409214598511867
for 51 R-squared PLSR: 0.8409214598511867
for 52 R-squared PLSR: 0.8409214598511867
for 53 R-squared PLSR: 0.8409214598511867
for 54 R-squared PLSR: 0.8409214598511867
for 55 R-squared PLSR: 0.8409214598511867
for 56 R-squared PLSR: 0.8409214598511867
for 57 R-squared PLSR: 0.8409214598217944
for 58 R-squared PLSR: 0.8409214598511867
for 59 R-squared PLSR: 0.8409214598511867
for 60 R-squared PLSR: 0.8409199963014381
for 61 R-squared PLSR: 0.8409213063733861
for 62 R-squared PLSR: 0.8409185465232059
for 63 R-squared PLSR: 0.8409199962883203
for 64 R-squared PLSR: 0.8409017428422165
for 65 R-squared PLSR: 0.8409214598511867
for 66 R-squared PLSR: 0.8409199962883201
for 67 R-squared PLSR: 0.840901742842453
for 68 R-squared PLSR: 0.8409185429399584
for 69 R-squared PLSR: 0.8409199962883201
for 70 R-squared PLSR: 0.840901742842453
for 71 R-squared PLSR: 0.8409214598511859
for 72 R-squared PLSR: 0.8409199962883201
for 73 R-squared PLSR: 0.840901742842453
for 74 R-squared PLSR: 0.8409185429399584
for 75 R-squared PLSR: 0.8409199962883203
for 76 R-squared PLSR: 0.840901742842453
for 77 R-squared PLSR: 0.8409210615768394
for 78 R-squared PLSR: 0.8409199962883203
for 79 R-squared PLSR: 0.840901742842453
for 80 R-squared PLSR: 0.8409185429399583
for 81 R-squared PLSR: 0.8409199956013497
for 82 R-squared PLSR: 0.840901742842453
for 83 R-squared PLSR: 0.8409210615768323
for 84 R-squared PLSR: 0.8409180769314374
for 85 R-squared PLSR: 0.840901742842453
for 86 R-squared PLSR: 0.8409154728470036
for 87 R-squared PLSR: 0.8409180769307937
for 88 R-squared PLSR: 0.840901742027984
for 89 R-squared PLSR: 0.8409210615768323
for 90 R-squared PLSR: 0.8409180769307937
for 91 R-squared PLSR: 0.8409010768809977
for 92 R-squared PLSR: 0.8409154728468132
for 93 R-squared PLSR: 0.8409180769307937
for 94 R-squared PLSR: 0.8409010768809979
for 95 R-squared PLSR: 0.8409191432502304
for 96 R-squared PLSR: 0.8409180769307935
for 97 R-squared PLSR: 0.8409010768809978
for 98 R-squared PLSR: 0.8409154728468132
for 99 R-squared PLSR: 0.8409180769307937

plt.plot(rsquared)
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Lesson%205%20PLSR_component%20accuracy.png)