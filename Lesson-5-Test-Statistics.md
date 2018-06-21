Fitting the model without newspapers

```python
import math
import warnings

from IPython.display import display
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import linear_model
import statsmodels.formula.api as smf

# Display preferences.
%matplotlib inline
pd.options.display.float_format = '{:.3f}'.format

# Suppress annoying harmless error.
warnings.filterwarnings(
    action="ignore",
    module="scipy",
    message="^internal gelsd"
)

# Acquire, load, and preview the data.
data = pd.read_csv('https://tf-curricula-prod.s3.amazonaws.com/data-science/Advertising.csv')
#display(data.head())

# Write out the model formula.
# Your dependent variable on the right, independent variables on the left
# Use a ~ to represent an '=' from the functional form
linear_formula = 'Sales ~ TV+Radio'

# Fit the model to our data using the formula.
lm = smf.ols(formula=linear_formula, data=data).fit()

print("parameters " + str(lm.params))
print("values " + str(lm.pvalues))
print("rsquared " + str(lm.rsquared))
print("adjusted rsquared " + str(lm.rsquared_adj))

#results
parameters Intercept   2.921
TV          0.046
Radio       0.188
dtype: float64
values Intercept   0.000
TV          0.000
Radio       0.000
dtype: float64
rsquared 0.8971942610828956
adjusted rsquared 0.8961505479974428
```

No it is not that different as it is less than .00003 off... although I am not sure why the pvalues now all drop to 0.  I guess that means that the newspaper feature is noise.

