I really can't improve unless I make the sample size smaller or the word filter stricter, or looser.

I did testing here already: https://github.com/alexanderlee08/data-science-unit-2/wiki/Lesson-3-Drill-Notes-In-Sample-evaluation-and-cross-validation

The original code is pasted below, with a keyword filter at mean + one standard deviation and 10 sample folds just like the example from the lesson.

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

df = pd.read_csv("Google Drive/Python/amazon_cells_labelled.txt", delimiter= '\t', header=None)
df.columns = ['message', 'good']

#To make things easier, I will make everything lower case.
df['message'] = df['message'].str.lower()

good = list()

#Since the data contains characters that are not words, I remove those.  This includes ellipses and non-letters.
df['message'] = df['message'].str.replace('\.\.\.', ' ')
df['message'] = df['message'].apply(lambda x: re.sub(r'[^a-zA-Z ]', '', x))
df[df['good'] == 1]['message'].str.split().apply(good.extend)

#Here we count how many of each word appears and create a dictionary containing the number of appearances per word.
goodnumber = Counter(good)
goodfilter = list()

for key, value in goodnumber.items():
    if value > 19:
        if (key not in goodfilter):
            goodfilter.append(key)

for key in goodfilter:
    df[str(key)] = df.message.str.contains(' ' + str(key) + ' ', case=False)
    
df['allcaps'] = df.message.str.isupper()
df['good'] = (df['good'] == 1)

data = df[goodfilter + ['allcaps']]
target = df['good']

from sklearn.naive_bayes import BernoulliNB

bnb = BernoulliNB()
bnb.fit(data, target)
y_pred = bnb.predict(data)
print("Number of mislabeled points out of a total {} points : {}".format(
    data.shape[0],
    (target != y_pred).sum()
))

#results: Number of mislabeled points out of a total 1000 points : 0

from sklearn.model_selection import cross_val_score
cross_val_score(bnb, data, target, cv=10)

#results: array([1., 1., 1., 1., 1., 1., 1., 1., 1., 1.])

#Let's try to do a variable cv.  Let's say, CV as 3 first.

cv = 10

#number to sample is (number of samples in df)/(number of times to sample); let's call it ft for fold times.
print(df.shape[0])
ft = df.shape[0] // cv
print(ft)
for index in range(cv):
    for index in range(cv):
    dfsample = df[goodfilter + ['allcaps']].sample(n = ft)
    sampletarget = dfsample['good']
    bnb = BernoulliNB()
    bnb.fit(dfsample, sampletarget)
    y_pred = bnb.predict(dfsample)
    print("Number of mislabeled points out of a total {} points : {}".format(dfsample.shape[0], (sampletarget != y_pred).sum()))

#results
#1000
#100
#Number of mislabeled points out of a total 1000 points : 0
#Number of mislabeled points out of a total 1000 points : 0
#Number of mislabeled points out of a total 1000 points : 0
#Number of mislabeled points out of a total 1000 points : 0
#Number of mislabeled points out of a total 1000 points : 0
#Number of mislabeled points out of a total 1000 points : 0
#Number of mislabeled points out of a total 1000 points : 0
#Number of mislabeled points out of a total 1000 points : 0
#Number of mislabeled points out of a total 1000 points : 0
#Number of mislabeled points out of a total 1000 points : 0

from sklearn.metrics import confusion_matrix
confusion_matrix(target, y_pred)

#array([[948,   0], [  0,  52]])

```

I could use a different data set to answer these questions.

I will pick the one from yelp.

One from yelp might have a different standard deviation and mean threshold.

```python
goodlist = list(goodnumber.values())
print(np.mean(goodlist))
print(np.std(goodlist))

#results:
4.164763458401305
14.61045899541179
```

It looks like the filter will be set at 19 again. At 19 using the entire sample set, I have 0 errors.  At a fold value of 15, I have a sample set of 66 items but the error is still pretty low.:

Number of mislabeled points out of a total 66 points : 1
Number of mislabeled points out of a total 66 points : 1
Number of mislabeled points out of a total 66 points : 1
Number of mislabeled points out of a total 66 points : 2
Number of mislabeled points out of a total 66 points : 3
Number of mislabeled points out of a total 66 points : 2
Number of mislabeled points out of a total 66 points : 2
Number of mislabeled points out of a total 66 points : 2
Number of mislabeled points out of a total 66 points : 1
Number of mislabeled points out of a total 66 points : 1
Number of mislabeled points out of a total 66 points : 2
Number of mislabeled points out of a total 66 points : 2
Number of mislabeled points out of a total 66 points : 2
Number of mislabeled points out of a total 66 points : 2
Number of mislabeled points out of a total 66 points : 1

### Do any of your classifiers seem to overfit?
I know from when I originally made the good filter, that allowing words that were at the mean overfit, because the errors went up.  So changing the threshold for how often a word needs to reappear seems really important in making sure overfit errors -- false negatives -- don't show up.

### Which seem to perform the best? Why?
The ones with a bigger sample size perform better.  The ones with less false negatives do better.

### Which features seemed to be most impactful to performance?
Unless I am misunderstanding, I have already answered this question.
( check frequency of words in good, vs bad and choose words for the model based on this difference)