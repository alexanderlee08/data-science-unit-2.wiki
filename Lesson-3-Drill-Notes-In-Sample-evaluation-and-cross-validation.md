Below is the custom code for cross validation.  I have included the original code as well.

```python
get_ipython().run_line_magic('matplotlib', 'inline')
import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter

#df = pd.read_csv("Google Drive/Python/imdb_labelled.txt", delimiter= '\t', header=None)
#df = pd.read_csv("Google Drive/Python/yelp_labelled.txt", delimiter= '\t', header=None)
df = pd.read_csv("Google Drive/Python/amazon_cells_labelled.txt", delimiter= '\t', header=None)
df.columns = ['message', 'good_target']

#To make things easier, I will make everything lower case.
df['message'] = df['message'].str.lower()

good = list()

#Since the data contains characters that are not words, I remove those.  This includes ellipses and non-letters.
df['message'] = df['message'].str.replace('\.\.\.', ' ')
df['message'] = df['message'].apply(lambda x: re.sub(r'[^a-zA-Z ]', '', x))
df[df['good_target'] == 1]['message'].str.split().apply(good.extend)

#Here we count how many of each word appears and create a dictionary containing the number of appearances per word.
goodnumber = Counter(good)
goodfilter = list()

for key, value in goodnumber.items():
    if value > 1:
        if (key not in goodfilter):
            goodfilter.append(key)

for key in goodfilter:
    df[str(key)] = df.message.str.contains(' ' + str(key) + ' ', case=False)
    
df['allcaps'] = df.message.str.isupper()
df['good_target'] = (df['good_target'] == 1)

data = df[goodfilter + ['allcaps']]
target = df['good_target']

from sklearn.naive_bayes import BernoulliNB

bnb = BernoulliNB()
bnb.fit(data, target)
y_pred = bnb.predict(data)
print("Number of mislabeled points out of a total {} points : {}".format(
    data.shape[0],
    (target != y_pred).sum()
))

folds = 5
fold_results = []
for x in range(folds):
    df_shuffle = df.sample(frac=1)
    training = df_shuffle[df_shuffle.index % folds != x]
    validation = df_shuffle[df_shuffle.index % folds == x]
    bnb = BernoulliNB()
    training_test = training[goodfilter + ['allcaps']]
    validation_test = validation[goodfilter + ['allcaps']]
    bnb.fit(training_test, training['good_target'])
    y_pred = bnb.predict(validation_test) 
    accuracy = (validation['good_target'] != y_pred).sum()
    print("Number of mislabeled points out of a total {} points : {}".format(validation_test.shape[0], accuracy))
    cm = confusion_matrix(validation['good_target'], y_pred)
    print("Specificity: {}".format(cm[0][1] / (cm[0][1] + cm[1][1])))
    print("Sensitivity: {}".format(cm[0][0] / (cm[1][0] + cm[0][0])))
    fold_results.append(1 - accuracy / validation_test.shape[0])
print(fold_results)
```

results:
Number of mislabeled points out of a total 200 points : 70
Specificity: 0.3116883116883117
Sensitivity: 0.6260162601626016
Number of mislabeled points out of a total 200 points : 66
Specificity: 0.2898550724637681
Sensitivity: 0.648854961832061
Number of mislabeled points out of a total 200 points : 63
Specificity: 0.1728395061728395
Sensitivity: 0.5882352941176471
Number of mislabeled points out of a total 200 points : 58
Specificity: 0.22988505747126436
Sensitivity: 0.6637168141592921
Number of mislabeled points out of a total 200 points : 63
Specificity: 0.3625
Sensitivity: 0.7166666666666667
[0.65, 0.6699999999999999, 0.685, 0.71, 0.685]

Sensitivity is the percentage of positives correctly identified, in our case 198/747 or 27%. This shows how good we are at catching positives, or how sensitive our model is to identifying positives.

Specificity is just the opposite, the percentage of negatives correctly identified, 4770/4825 or 99%.