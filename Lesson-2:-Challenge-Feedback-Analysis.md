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
df.columns = ['message', 'good_target']

#To make things easier, I will make everything lower case.
df['message'] = df['message'].str.lower()
```

The next steps is to make the filter.

```python
good = list()

#Since the data contains characters that are not words, I remove those.  This includes ellipses and non-letters.
df['message'] = df['message'].str.replace('\.\.\.', ' ')
df['message'] = df['message'].apply(lambda x: re.sub(r'[^a-zA-Z ]', '', x))
df[df['good_target'] == 1]['message'].str.split().apply(good.extend)

#Here we count how many of each word appears and create a dictionary containing the number of appearances per word.
goodnumber = Counter(good)
goodfilter = list()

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

There are two options here.  I can take the mean, or I can go for a smaller set and take the mean + one standard deviation.  I will try first the mean and then the mean + one standard deviation.  

First I will walk you through how I calculate the model for the words.  The following code filters out all occurrences less than the mean (which less than 4.5).

```python
for key, value in goodnumber.items():
    if value > 4:
        if (key not in goodfilter):
            goodfilter.append(key)
```

Next I add the spaces to the words so as to avoid selecting parts of words.  Then I set up the heatmap following the guided exercise.

```python
for key in goodfilter:
    df[str(key)] = df.message.str.contains(' ' + str(key) + ' ', case=False)

df['allcaps'] = df.message.str.isupper()
df['good_target'] = (df['good_target'] == 1)

sns.heatmap(df.corr())
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/challenge2_good_heatmap.png)

There's nothing glaring here, otherwise it would show up as white. 

Now we can create the training set and the target and we can run the test.

```python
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
```

*Number of mislabeled points out of a total 1000 points : 258*

When I try again with the mean + a standard deviation (rounded up to 19) the result was

*Number of mislabeled points out of a total 1000 points : 305*

It looks like using the mean to throw out 50% of the occurrences is better.  Dropping the keyword count to 1 to fit the median actually improves the mislabeled points:

*Number of mislabeled points out of a total 1000 points : 209*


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

When I run the classifier this is the result: *Number of mislabeled points out of a total 748 points : 141*

When trying for yelp this is the result: *Number of mislabeled points out of a total 1000 points : 194*




