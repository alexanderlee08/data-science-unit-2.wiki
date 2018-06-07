To build an exact model, I want to go through all of the rows based on the label (good or bad) and count all the occurrences of each word as it appears under the appropriate label.  From a word count, I can then throw out all the low appearing values

The first step is to read the data.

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
```

I decided to make two filters, one for words appearing under the bad label and one for words appearing under the good label.

```python
bad = list()
good = list()

#Since the data contains characters that are not words, I remove those.  This includes ellipses and non-letters.
df['message'] = df['message'].str.replace('\.\.\.', ' ')
df['message'] = df['message'].apply(lambda x: re.sub(r'[^a-zA-Z ]', '', x))
df[df['good'] == 1]['message'].str.split().apply(good.extend)
df[df['good'] == 0]['message'].str.split().apply(bad.extend)

#Here we count how many of each word appears and create a dictionary containing the number of appearances per word.
goodnumber = Counter(good)
goodfilter = list()

badnumber = Counter(bad)
badfilter = list()
```

Now I am ready to create the training set.  However, since my number of good words contains words that have appeared only once I don't want to label all those instances as good.  I decided to calculate the mean of the word appearances and then discard half the set.

Below is a graph showing a histogram of word occurrences.  Over half the words show up only once (making the median 1) so that I zoom into the relevant corner so you can see how skewed the distribution is.

```python
goodlist = list(goodnumber.values())
plt.hist(goodlist, bins = 100)
plt.xlabel('Number of appearances')
plt.ylabel('Number of Words per appearance')
plt.xlim(0, 50)
plt.ylim(0, 100)
plt.axvline(np.mean(goodlist), color='r')
print(np.mean(goodlist))
print(np.std(goodlist))

#results
4.414788097385031
14.586800531720854
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/challenge2_good_hist_v2.png)

There are two options here.  I can take the mean, or I can go for a smaller set and take the mean + one standard deviation.  I will try first the mean and then the mean + one standard deviation.  I will do the same for the bad words and compare their results.

First I will walk you through how I calculate the model for the words.  The following code filters out all occurrences less than the mean (which in both cases is less than 4.5).

```python
for key, value in goodnumber.items():
    if value > 4:
        if (key not in goodfilter):
            goodfilter.append(key)

for key, value in badnumber.items():
    if value > 4:
        if (key not in badfilter):
            badfilter.append(key)
```

Next I add the spaces to the words so as to avoid selecting parts of words.  Then I set up the heatmap following the guided exercise.

```python
for key in goodfilter:
    df[str(key)] = df.message.str.contains(' ' + str(key) + ' ', case=False)

df['allcaps'] = df.message.str.isupper()
df['good'] = (df['good'] == 1)

sns.heatmap(df.corr())
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/challenge2_good_heatmap.png)

There's nothing glaring here, otherwise it would show up as white. 

Now we can create the training set and the target and we can run the test.

```python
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
```

*Number of mislabeled points out of a total 1000 points : 3*

When I try again with the mean + a standard deviation (rounded up to 19) the result was

*Number of mislabeled points out of a total 1000 points : 0*

So it seemed the 3 was case by overfitting.  The pertinent information was contained in the higher occurring words.

I decide to do the same for bad.

The process is the same.  The heatmap looks very similar:

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/challenge2_bad_heatmap.png)

at mean: *Number of mislabeled points out of a total 1000 points : 5*
at mean + one standard deviation: *Number of mislabeled points out of a total 1000 points : 354*

Out of curiousity, for good, I decide to try two standard deviations.

at mean + two standard deviations: *Number of mislabeled points out of a total 1000 points : 0*

The good classifier seems to work much better than the bad one.  Is this done on purpose with data that is made easier to be processed for naive bayes based on the label?  I would imagine so.

### Testing with IMDB and Yelp

I read the data, set it up for processing and then run 

```python
df3 = pd.read_csv("Google Drive/Python/imdb_labelled.txt", delimiter= '\t', header=None)
df3.columns = ['message', 'good']
df3['message'] = df['message'].str.upper()

#From here I set up the data and the target.
df3['allcaps'] = df3.message.str.isupper()
df3['good'] = (df3['good'] == 1)
#Here I get an error, so I remove the problem values.
gf2 = list(set(goodfilter) - set(['great', 'for', 'the', 'is', 'have', 'this', 'and', 'was', 'very', 'to', 'a', 'phone', 'works', 'i', 'with', 'my', 'it', 'product', 'of', 'on', 'in']))
data = df3[gf2 + ['allcaps']]
target = df3['good']
```

When I run the classifier this is the result: *Number of mislabeled points out of a total 748 points : 0*

When trying for yelp this is the result: *Number of mislabeled points out of a total 1000 points : 0*




