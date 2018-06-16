Since this exercise is meant to try and find the best fit for the data and I built a filter that can easily change the threshold for what is to be included to construct the filter, I figured the best way to find the best threshold to avoid overfitting is to chart all possible thresholds from the median (which was a threshold of 1) to the mean plus one standard deviation. However, since I charted the accuracy from one standard deviation and it looks like the accuracy was going up, I decided to use the mean plus two standard deviations.

What I would expect to find would be that the accuracy would go down as too many words were eliminated.

```python
get_ipython().run_line_magic('matplotlib', 'inline')
import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_score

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

threshold = 34
fold_results = []

df_shuffle = df.sample(frac=1)
training = df_shuffle[df_shuffle.index % 5 != 0].copy(deep=True)
validation = df_shuffle[df_shuffle.index % 5 == 0].copy(deep=True)

false_positive = []
false_negative = []
true_positive = []
total_false = []
true_negative = []
specificity = []
sensitivity = []

for cut in range(1, threshold):
    goodfilter = list()
    for key, value in goodnumber.items():
        if value >= cut:
            if (key not in goodfilter):
                goodfilter.append(key)
    
    print("Words collected in filter " + str(len(goodfilter)))
    for key in goodfilter:
        training[str(key)] = training.message.str.contains(' ' + str(key) + ' ', case=False)
    
    training['allcaps'] = training.message.str.isupper()
    training_test = training[goodfilter + ['allcaps']]
    print("Threshold is " + str(cut))
    
    bnb = BernoulliNB()
    bnb.fit(training_test, training['good_target'])
    y_pred = bnb.predict(training_test) 
    accuracy = (training['good_target'] != y_pred).sum()
    print("Number of mislabeled points out of a total {} points : {}".format(training['good_target'].shape[0], accuracy))
    cross_val_score(bnb, training_test, training['good_target'], cv=5)
    cm = confusion_matrix(training['good_target'], y_pred)
    fold_results.append(1 - accuracy / training_test.shape[0])
    print(cm)
    false_positive.append(cm[0][1])
    false_negative.append(cm[0][0])
    total_false = (cm[0][1] + cm[0][0])
    true_positive.append(cm[1][1])
    true_negative.append(cm[1][0])
    sensitivity.append(cm[1][1] / (cm[1][1] + cm[0][0]))
    specificity.append(cm[1][0] / (cm[1][0] + cm[0][1]))

#results
Words collected in filter 1109
Threshold is 1
Number of mislabeled points out of a total 800 points : 152
[[388  11]
 [141 260]]
Words collected in filter 437
Threshold is 2
Number of mislabeled points out of a total 800 points : 164
[[362  37]
 [127 274]]
Words collected in filter 284
Threshold is 3
Number of mislabeled points out of a total 800 points : 183
[[355  44]
 [139 262]]
Words collected in filter 209
Threshold is 4
Number of mislabeled points out of a total 800 points : 195
[[346  53]
 [142 259]]
Words collected in filter 166
Threshold is 5
Number of mislabeled points out of a total 800 points : 196
[[340  59]
 [137 264]]
Words collected in filter 136
Threshold is 6
Number of mislabeled points out of a total 800 points : 208
[[336  63]
 [145 256]]
Words collected in filter 121
Threshold is 7
Number of mislabeled points out of a total 800 points : 213
[[333  66]
 [147 254]]
Words collected in filter 106
Threshold is 8
Number of mislabeled points out of a total 800 points : 216
[[333  66]
 [150 251]]
Words collected in filter 91
Threshold is 9
Number of mislabeled points out of a total 800 points : 221
[[333  66]
 [155 246]]
Words collected in filter 83
Threshold is 10
Number of mislabeled points out of a total 800 points : 220
[[333  66]
 [154 247]]
Words collected in filter 76
Threshold is 11
Number of mislabeled points out of a total 800 points : 219
[[333  66]
 [153 248]]
Words collected in filter 70
Threshold is 12
Number of mislabeled points out of a total 800 points : 221
[[332  67]
 [154 247]]
Words collected in filter 61
Threshold is 13
Number of mislabeled points out of a total 800 points : 238
[[325  74]
 [164 237]]
Words collected in filter 58
Threshold is 14
Number of mislabeled points out of a total 800 points : 241
[[324  75]
 [166 235]]
Words collected in filter 55
Threshold is 15
Number of mislabeled points out of a total 800 points : 242
[[325  74]
 [168 233]]
Words collected in filter 52
Threshold is 16
Number of mislabeled points out of a total 800 points : 247
[[327  72]
 [175 226]]
Words collected in filter 50
Threshold is 17
Number of mislabeled points out of a total 800 points : 247
[[328  71]
 [176 225]]
Words collected in filter 49
Threshold is 18
Number of mislabeled points out of a total 800 points : 247
[[327  72]
 [175 226]]
Words collected in filter 47
Threshold is 19
Number of mislabeled points out of a total 800 points : 247
[[326  73]
 [174 227]]
Words collected in filter 45
Threshold is 20
Number of mislabeled points out of a total 800 points : 250
[[327  72]
 [178 223]]
Words collected in filter 41
Threshold is 21
Number of mislabeled points out of a total 800 points : 266
[[326  73]
 [193 208]]
Words collected in filter 37
Threshold is 22
Number of mislabeled points out of a total 800 points : 273
[[320  79]
 [194 207]]
Words collected in filter 33
Threshold is 23
Number of mislabeled points out of a total 800 points : 267
[[322  77]
 [190 211]]
Words collected in filter 32
Threshold is 24
Number of mislabeled points out of a total 800 points : 266
[[324  75]
 [191 210]]
Words collected in filter 30
Threshold is 25
Number of mislabeled points out of a total 800 points : 271
[[325  74]
 [197 204]]
Words collected in filter 29
Threshold is 26
Number of mislabeled points out of a total 800 points : 275
[[323  76]
 [199 202]]
Words collected in filter 27
Threshold is 27
Number of mislabeled points out of a total 800 points : 277
[[313  86]
 [191 210]]
Words collected in filter 26
Threshold is 28
Number of mislabeled points out of a total 800 points : 276
[[313  86]
 [190 211]]
Words collected in filter 26
Threshold is 29
Number of mislabeled points out of a total 800 points : 276
[[313  86]
 [190 211]]
Words collected in filter 26
Threshold is 30
Number of mislabeled points out of a total 800 points : 276
[[313  86]
 [190 211]]
Words collected in filter 26
Threshold is 31
Number of mislabeled points out of a total 800 points : 276
[[313  86]
 [190 211]]
Words collected in filter 23
Threshold is 32
Number of mislabeled points out of a total 800 points : 280
[[311  88]
 [192 209]]
Words collected in filter 22
Threshold is 33
Number of mislabeled points out of a total 800 points : 277
[[311  88]
 [189 212]]
```

It looks like the number of inaccuracies steadily increases as the number of words that are in the filter drops.

We can chart this along with the # of false readings and the sensitivity and specificity.

```python
from matplotlib.ticker import FixedFormatter

plt.figure(figsize=(15,10))
plt.plot(fold_results)
xax = plt.gca().get_xaxis()
plt.gca().set_xticks(range(0, 33))
xax.set_major_formatter(FixedFormatter(range(1, 35)))
plt.ylabel('% accurate')
plt.xlabel('threshold for cut off')
plt.show()

fig = plt.figure(figsize=(20,5))
ax1 = fig.add_subplot(121)
ax1.plot(false_positive, color = 'r', label='false negative')
ax1.plot(false_negative, color = 'b', label='false positive')
ax1.set(title="# of Errors", xlabel="cut off threshold", ylabel="incorrectly identified")
ax1.set_xticks(range(0, 33))
xax.set_major_formatter(FixedFormatter(range(1, 35)))
ax1.legend()

ax2 = fig.add_subplot(122)
ax2.set(title="Accuracy breakdown", xlabel="cut off threshold", ylabel="% correctly identified")
ax2.plot(sensitivity, color = 'g', label='sensitivity')
ax2.plot(specificity, color = 'k', label='specificity')
ax2.set_xticks(range(0, 33))
xax.set_major_formatter(FixedFormatter(range(1, 35)))
ax2.legend()
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Lesson3%20Challenge%20pltv2.png)

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Lesson3%20Challenge%20spec%20and%20false_v5.png)

From here we see there is a drop in errors at 2 followed by a rise in errors, just as there is a drop in accuracy at 2, followed by some fluctuations.  This suggests that there is plenty of overfitting since after 2, the number of false negatives and false positives rise.

We can run the validation then at 2, since the threshold at 2 appears to generate the best model.

When we run the model with a threshold of 2 on the validation data, we get:


```python
goodfilter = list()
for key, value in goodnumber.items():
    if value >= 2:
        if (key not in goodfilter):
            goodfilter.append(key)

print("Words collected in filter " + str(len(goodfilter)))
for key in goodfilter:
    training[str(key)] = training.message.str.contains(' ' + str(key) + ' ', case=False)
    validation[str(key)] = validation.message.str.contains(' ' + str(key) + ' ', case=False)

training['allcaps'] = training.message.str.isupper()
validation['allcaps'] = validation.message.str.isupper()
training_test = training[goodfilter + ['allcaps']]
validation_test = validation[goodfilter + ['allcaps']]
print("Threshold is 2.")

bnb = BernoulliNB()
bnb.fit(training_test, training['good_target'])
y_pred = bnb.predict(validation_test) 
accuracy = (validation['good_target'] != y_pred).sum()
print("Number of mislabeled points out of a total {} points : {}".format(validation['good_target'].shape[0], accuracy))
cross_val_score(bnb, validation_test, validation['good_target'], cv=5)
cm = confusion_matrix(validation['good_target'], y_pred)
fold_results.append(1 - accuracy / training_test.shape[0])
print(cm)
print('Sensitivity: ' + str(cm[1][1] / (cm[1][1] + cm[1][0])))
print('Specificity: ' + str(cm[0][0] / (cm[0][0] + cm[0][1])))

#results
Words collected in filter 437
Threshold is 2.
Number of mislabeled points out of a total 200 points : 70
[[77 24]
 [46 53]]
Sensitivity: 0.5353535353535354
Specificity: 0.7623762376237624
```

In comparison we can run the same test on the entire data set we get:

```python
Words collected in filter 437
Threshold is 2.
Number of mislabeled points out of a total 1000 points : 234
[[439  61]
 [173 327]]
Sensitivity: 0.654
Specificity: 0.878
```

So it looks like with this model there is some overfitting going on, as the bias is towards the data that it was trained on.  When we use data the model has never seen (validation only) our results are not as good.

So we can eliminate some of the overfitted words, and then keep words that have a high mean difference between the labels.

In order to try and find the overfitting, there are two approaches.  One way is to eliminate words that occur in the bad label more than or equal their occurrences in the good label.  The second way is to try and pick out the common words.  I will show the code for both and re-run the validation test to see if we can't beat the results above.

```python
#this is to remove the common words
goodfilter = list()
for key, value in goodnumber.items():
    if value >= 2:
        if (key not in goodfilter):
            goodfilter.append(key)
#goodfilter.remove(['for', 'the', 'is'])
remove_list = ['the', 'is', 'if', 'must', 'did', 'got', 'cut', 'off', 'dont', 'do', 'we', 'know', 'some', 's', 'take', 'an', 'then', 'by', 'you', 'im', 'thats', 'into', 'of', 'yet', 'this', 'are', 'than', 'or', 'and', 'i', 'with', 'my', 'as', 'are,' 'he', 'was', 'any', 'who', 'a', 'ive', 'razr', 'it', 'at', 'still', 'just', 'in', 'gets', 'seems', 'though', 'to', 'but', 'how', 'which', 'get', 'your', 'igo', 'am', 'that', 'say', 'so']
goodfilter2 = [x for x in goodfilter if x not in remove_list]

#this is to remove the words that occur at least as often in the bad label as the good label
good_list = list()
bad_list = list()

df[df['good_target'] == 1]['message'].str.split().apply(good_list.extend)
df[df['good_target'] == 0]['message'].str.split().apply(bad_list.extend)

good_no_bad = list()

bad_number = Counter(bad_list)
good_number = Counter(good_list)
for key, value in good_number.items():
    if (value > 1):
        if ((key not in bad_number.keys()) | (value > bad_number[key])):
            good_no_bad.append(key)

```

When I run the model with the common words removed, this is the result:

```python
Words collected in filter 380
Threshold is 2.
Number of mislabeled points out of a total 200 points : 74
[[79 22]
 [52 47]]
Sensitivity: 0.47474747474747475
Specificity: 0.7821782178217822
```

When I run the model with words occurring more frequently or just as frequently in the bad label, this is the result:

```python
Words collected in filter 276
Threshold is 2.
Number of mislabeled points out of a total 200 points : 77
[[79 22]
 [55 44]]
Sensitivity: 0.4444444444444444
Specificity: 0.7821782178217822
```

This is even worse!  In both cases, the additional modifications did worse at labeling what was to be good as the validation model had a sensitivity of 54% and a specificity of 88%.

Perhaps our training set of 800 lines is too small to be effective, although a difference of 7 or 4 (70 vs 77 and 74) is not too bad, as we drop the number of words from 437 to 380 and then 276.

If I combine both filters I get this:

```python
Words collected in filter 250
Threshold is 2.
Number of mislabeled points out of a total 200 points : 73
[[83 18]
 [55 44]]
Sensitivity: 0.4444444444444444
Specificity: 0.8217821782178217
```

Interestingly, combing both increases the specificity but reduces sensitivity... but considering the number of words that are included at 250 that is almost half the number of words with an unaltered threshold of 2.

Just for comparison, if I train the model on the entire dataset and then remove the common words the result that the sensitivity decreases and the specificity increases.

```python
Words collected in filter 380
Threshold is 2.
Number of mislabeled points out of a total 1000 points : 249
[[447  53]
 [196 304]]
Sensitivity: 0.608
Specificity: 0.894
```
When I only keep words that occur more often in the good filter, sensitivity decreases more but specificity increases.

```python
Words collected in filter 276
Threshold is 2.
Number of mislabeled points out of a total 1000 points : 273
[[453  47]
 [226 274]]
Sensitivity: 0.548
Specificity: 0.906
```

When I run both, sensitivity decreases further but specificity increases even more.

```python
Words collected in filter 250
Threshold is 2.
Number of mislabeled points out of a total 1000 points : 271
[[461  39]
 [232 268]]
Sensitivity: 0.536
Specificity: 0.922
```
It seems that we are not getting enough examples of the good label with less words when we consider the entire dataset.

I would have to say that I think we need more data than 1000 or so lines.

