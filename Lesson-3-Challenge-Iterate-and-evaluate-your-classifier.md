Since this exercise is meant to try and find the best fit for the data and I built a filter that can easily change the threshold for what is to be included to construct the filter, I figured the best way to find the best threshold to avoid overfitting is to chart all possible thresholds from the median (which was a threshold of 1) to the mean plus one standard deviation.  However, since I charted the accuracy from one standard deviation and it looks like the accuracy was going up, I decided to use the mean plus two standard deviations.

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
master_false_positive = []
master_false_negative = []
master_true_positive = []
master_true_negative = []
fold_results = []

for cut in range(1, threshold):
    goodfilter = list()
    for key, value in goodnumber.items():
        if value >= cut:
            if (key not in goodfilter):
                goodfilter.append(key)
    
    print("Words collected in filter " + str(len(goodfilter)))
    for key in goodfilter:
        df[str(key)] = df.message.str.contains(' ' + str(key) + ' ', case=False)
    
    df['allcaps'] = df.message.str.isupper()
    df['good_target'] = (df['good_target'] == 1)
    false_positive = []
    false_negative = []
    true_positive = []
    true_negative = []
    folds = 5
    print("Threshold is " + str(cut))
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
        #print("Specificity: {}".format(cm[0][1] / (cm[0][1] + cm[1][1])))
        #print("Sensitivity: {}".format(cm[0][0] / (cm[1][0] + cm[0][0])))
        fold_results.append(1 - accuracy / validation_test.shape[0])

        false_positive.append(cm[0][1])
        false_negative.append(cm[0][1])
        true_positive.append(cm[1][1])
        true_negative.append(cm[0][0])
    master_false_positive.append(false_positive)
    master_false_negative.append(false_negative)
    master_true_positive.append(true_positive)
    master_true_negative.append(true_negative)

#At this point the results are:
Words collected in filter 1109
Threshold is 1
Number of mislabeled points out of a total 200 points : 77
Number of mislabeled points out of a total 200 points : 75
Number of mislabeled points out of a total 200 points : 72
Number of mislabeled points out of a total 200 points : 61
Number of mislabeled points out of a total 200 points : 66
Words collected in filter 437
Threshold is 2
Number of mislabeled points out of a total 200 points : 70
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 58
Number of mislabeled points out of a total 200 points : 63
Words collected in filter 284
Threshold is 3
Number of mislabeled points out of a total 200 points : 68
Number of mislabeled points out of a total 200 points : 62
Number of mislabeled points out of a total 200 points : 65
Number of mislabeled points out of a total 200 points : 58
Number of mislabeled points out of a total 200 points : 64
Words collected in filter 209
Threshold is 4
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 65
Number of mislabeled points out of a total 200 points : 60
Number of mislabeled points out of a total 200 points : 63
Words collected in filter 166
Threshold is 5
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 71
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 61
Number of mislabeled points out of a total 200 points : 68
Words collected in filter 136
Threshold is 6
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 75
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 68
Words collected in filter 121
Threshold is 7
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 72
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 60
Number of mislabeled points out of a total 200 points : 70
Words collected in filter 106
Threshold is 8
Number of mislabeled points out of a total 200 points : 68
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 59
Number of mislabeled points out of a total 200 points : 70
Words collected in filter 91
Threshold is 9
Number of mislabeled points out of a total 200 points : 69
Number of mislabeled points out of a total 200 points : 69
Number of mislabeled points out of a total 200 points : 68
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 69
Words collected in filter 83
Threshold is 10
Number of mislabeled points out of a total 200 points : 67
Number of mislabeled points out of a total 200 points : 69
Number of mislabeled points out of a total 200 points : 68
Number of mislabeled points out of a total 200 points : 60
Number of mislabeled points out of a total 200 points : 71
Words collected in filter 76
Threshold is 11
Number of mislabeled points out of a total 200 points : 65
Number of mislabeled points out of a total 200 points : 70
Number of mislabeled points out of a total 200 points : 70
Number of mislabeled points out of a total 200 points : 60
Number of mislabeled points out of a total 200 points : 72
Words collected in filter 70
Threshold is 12
Number of mislabeled points out of a total 200 points : 64
Number of mislabeled points out of a total 200 points : 69
Number of mislabeled points out of a total 200 points : 71
Number of mislabeled points out of a total 200 points : 61
Number of mislabeled points out of a total 200 points : 71
Words collected in filter 61
Threshold is 13
Number of mislabeled points out of a total 200 points : 65
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 68
Number of mislabeled points out of a total 200 points : 61
Number of mislabeled points out of a total 200 points : 71
Words collected in filter 58
Threshold is 14
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 74
Number of mislabeled points out of a total 200 points : 69
Number of mislabeled points out of a total 200 points : 62
Number of mislabeled points out of a total 200 points : 70
Words collected in filter 55
Threshold is 15
Number of mislabeled points out of a total 200 points : 68
Number of mislabeled points out of a total 200 points : 72
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 61
Number of mislabeled points out of a total 200 points : 68
Words collected in filter 52
Threshold is 16
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 72
Number of mislabeled points out of a total 200 points : 79
Number of mislabeled points out of a total 200 points : 62
Number of mislabeled points out of a total 200 points : 74
Words collected in filter 50
Threshold is 17
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 72
Number of mislabeled points out of a total 200 points : 80
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 74
Words collected in filter 49
Threshold is 18
Number of mislabeled points out of a total 200 points : 66
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 80
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 74
Words collected in filter 47
Threshold is 19
Number of mislabeled points out of a total 200 points : 64
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 80
Number of mislabeled points out of a total 200 points : 61
Number of mislabeled points out of a total 200 points : 70
Words collected in filter 45
Threshold is 20
Number of mislabeled points out of a total 200 points : 67
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 76
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 73
Words collected in filter 41
Threshold is 21
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 75
Number of mislabeled points out of a total 200 points : 75
Number of mislabeled points out of a total 200 points : 65
Number of mislabeled points out of a total 200 points : 73
Words collected in filter 37
Threshold is 22
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 76
Number of mislabeled points out of a total 200 points : 76
Number of mislabeled points out of a total 200 points : 62
Number of mislabeled points out of a total 200 points : 75
Words collected in filter 33
Threshold is 23
Number of mislabeled points out of a total 200 points : 72
Number of mislabeled points out of a total 200 points : 76
Number of mislabeled points out of a total 200 points : 77
Number of mislabeled points out of a total 200 points : 61
Number of mislabeled points out of a total 200 points : 75
Words collected in filter 32
Threshold is 24
Number of mislabeled points out of a total 200 points : 72
Number of mislabeled points out of a total 200 points : 76
Number of mislabeled points out of a total 200 points : 77
Number of mislabeled points out of a total 200 points : 61
Number of mislabeled points out of a total 200 points : 72
Words collected in filter 30
Threshold is 25
Number of mislabeled points out of a total 200 points : 71
Number of mislabeled points out of a total 200 points : 76
Number of mislabeled points out of a total 200 points : 77
Number of mislabeled points out of a total 200 points : 62
Number of mislabeled points out of a total 200 points : 71
Words collected in filter 29
Threshold is 26
Number of mislabeled points out of a total 200 points : 71
Number of mislabeled points out of a total 200 points : 76
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 59
Number of mislabeled points out of a total 200 points : 72
Words collected in filter 27
Threshold is 27
Number of mislabeled points out of a total 200 points : 72
Number of mislabeled points out of a total 200 points : 75
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 76
Words collected in filter 26
Threshold is 28
Number of mislabeled points out of a total 200 points : 71
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 74
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 76
Words collected in filter 26
Threshold is 29
Number of mislabeled points out of a total 200 points : 71
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 74
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 76
Words collected in filter 26
Threshold is 30
Number of mislabeled points out of a total 200 points : 71
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 74
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 76
Words collected in filter 26
Threshold is 31
Number of mislabeled points out of a total 200 points : 71
Number of mislabeled points out of a total 200 points : 73
Number of mislabeled points out of a total 200 points : 74
Number of mislabeled points out of a total 200 points : 63
Number of mislabeled points out of a total 200 points : 76
Words collected in filter 23
Threshold is 32
Number of mislabeled points out of a total 200 points : 75
Number of mislabeled points out of a total 200 points : 75
Number of mislabeled points out of a total 200 points : 75
Number of mislabeled points out of a total 200 points : 64
Number of mislabeled points out of a total 200 points : 75
Words collected in filter 22
Threshold is 33
Number of mislabeled points out of a total 200 points : 76
Number of mislabeled points out of a total 200 points : 74
Number of mislabeled points out of a total 200 points : 81
Number of mislabeled points out of a total 200 points : 67
Number of mislabeled points out of a total 200 points : 74

#since fold results contain all iterations of accuracy, we want the mean of each 5, since we take 5 folds for each threshold.
fold_results_mean = [sum(fold_results[i:i+5])/5.0 for i in range(0,len(fold_results),5)]

from matplotlib.ticker import FixedFormatter

plt.figure(figsize=(15,10))
plt.plot(fold_results_mean)
xax = plt.gca().get_xaxis()
plt.gca().set_xticks(range(0, 33))
xax.set_major_formatter(FixedFormatter(range(1, 35)))
plt.ylabel('% accurate')
plt.xlabel('threshold for cut off')
plt.show()
```

![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Lesson3%20Challenge%20plt.png)

### Do any of your classifiers seem to overfit?
Many of them seem overfit.  In fact, all threshold at 3 seems over fit.  When I run the same process as above on the data from yelp it appears that the threshold should be at 2, although for imdb the threshold should be at 3.
'
Yelp:
![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Lesson3%20Challenge%20yelp.png)

IMDB:
![](https://github.com/alexanderlee08/data-science-unit-2/blob/master/Lesson3%20Challenge%20plt%20imdb.png)

### Which seem to perform the best? Why?
2-3 or three seems to, according to the charts.  It seems like this provides enough data that is relevant without over selecting.

### Which features seemed to be most impactful to performance?
Shuffling the data seems to take the longest, as I have written it out using modulus.  Creating and validating the model also seems to take a long time.