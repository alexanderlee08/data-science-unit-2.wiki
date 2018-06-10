I tried to follow the example with the spam filter I made, and I had lots of trouble.  

Because there was 0% error rate at building a model from labeled good words at mean + one standard deviation., I thought if I changed the same size of the data, it would make a difference. 

But even if the keywords are 100% correct, the smaller sample size I use the more errors will crop up.

So I played around.  I went down to as low as 10 iterations at leave one out (100 sample size) and got a higher rate of errors, but different each time:

Number of mislabeled points out of a total 100 points : 4
Number of mislabeled points out of a total 100 points : 2
Number of mislabeled points out of a total 100 points : 2
Number of mislabeled points out of a total 100 points : 1
Number of mislabeled points out of a total 100 points : 3
Number of mislabeled points out of a total 100 points : 2
Number of mislabeled points out of a total 100 points : 3
Number of mislabeled points out of a total 100 points : 3
Number of mislabeled points out of a total 100 points : 4
Number of mislabeled points out of a total 100 points : 3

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

#19 is the cut off for one standard deviation above the mean.  All words have less often occurrences than that, get thrown out.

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

#result: array([1., 1., 1., 1., 1., 1., 1., 1., 1., 1.])

#Let's try to do a variable cv.  Let's say, CV as 10 first.
cv = 10

#number to sample is (number of samples in df)/(number of times to sample); let's call it ft for fold times.
print(df.shape[0])
ft = df.shape[0] // cv
print(ft)
for index in range(cv):
    dfsample = df[goodfilter + ['allcaps']].sample(n = ft)
    sampletarget = dfsample['good']
    bnb = BernoulliNB()
    bnb.fit(dfsample, sampletarget)
    y_pred = bnb.predict(dfsample)
    print("Number of mislabeled points out of a total {} points : {}".format(dfsample.shape[0], (sampletarget != y_pred).sum()))

#results
#1000
#1
#Number of mislabeled points out of a total 1000 points : 484 <-- this last message repeats 600 times.

from sklearn.metrics import confusion_matrix
confusion_matrix(target, y_pred)

#results array([[93,  0], [ 3,  4]])
```

When I tried a bigger sample size (1/3 fo the data) I got two with no errors, and one with three.

So there appears to be a trade off in terms of sample size and accuracy.  But if this is the case, then it seems like it would be very hard to decide what sample size one needs to get the optimal accuracy.
