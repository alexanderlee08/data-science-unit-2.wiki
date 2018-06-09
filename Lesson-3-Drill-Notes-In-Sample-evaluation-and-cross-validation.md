I tried to follow the example with the spam filter I made, and I had lots of trouble.  

Because there was 0% error, I thought if I changed the same size of the data, it would make a difference.  It turns out that no amount of sample size of the data would bring up an error because the model was always made off the same keywords, which turned out to be accurate at filtering good words with occurrences greater than 19, which if you remember is what was calculated from the labeled good words at mean + one standard deviation.

But if the keywords are 100% correct, then it doesn't matter which sample size I use, the model will still be 100% correct since there is no room for any errors to pop up.

So I played around.  I went down to as low was 1 for the sample size and it still had no problems.

So I went back to my model and instead lessened the sample size by increasing the number of occurrences the filter required.  I increased this number to 200.  With a sample size of 1 I finally got this message:

*Number of mislabeled points out of a total 1000 points : 484*

I wonder if this data wasn't picked because it was very consistent.

I paste the code below.  The custom model selection code I wrote is under the model selection code from SKLearn.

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
    if value > 200:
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

#results: Number of mislabeled points out of a total 1000 points : 484

from sklearn.model_selection import cross_val_score
cross_val_score(bnb, data, target, cv=10)

#result: array([0.55, 0.5 , 0.5 , 0.51, 0.62, 0.46, 0.46, 0.5 , 0.59, 0.47])

#Let's try to do a variable cv.  Let's say, CV as 3 first.

cv = 600

#number to sample is (number of samples in df)/(number of times to sample); let's call it ft for fold times.
print(df.shape[0])
ft = df.shape[0] // cv
print(ft)
for index in range(cv):
    sampledata = df.sample(n = ft)
    bnb = BernoulliNB()
    bnb.fit(data, target)
    y_pred = bnb.predict(data)
    print("Number of mislabeled points out of a total {} points : {}".format(data.shape[0], (target != y_pred).sum()))

#results
#1000
#1
#Number of mislabeled points out of a total 1000 points : 484 <-- this last message repeats 600 times.

from sklearn.metrics import confusion_matrix
confusion_matrix(target, y_pred)

#results array([[163, 337], [147, 353]])
```

When I tried a lower threshold for selecting which keywords (like 30) I still got 0 errors, so the confusion matrix and the number of mislabeled points are 0.
