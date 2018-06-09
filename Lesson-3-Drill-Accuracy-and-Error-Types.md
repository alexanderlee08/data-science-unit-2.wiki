First part is to reproduce the error... to reproduce:

*You should be getting 89.16% off of 4968 correctly classified messages and 604 incorrectly classified.*

```python
%matplotlib inline
import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns
# Grab and process the raw data.
data_path = ("https://raw.githubusercontent.com/Thinkful-Ed/data-201-resources/"
             "master/sms_spam_collection/SMSSpamCollection"
            )
sms_raw = pd.read_csv(data_path, delimiter= '\t', header=None)
sms_raw.columns = ['spam', 'message']

# Enumerate our spammy keywords.
keywords = ['click', 'offer', 'winner', 'buy', 'free', 'cash', 'urgent']

for key in keywords:
    sms_raw[str(key)] = sms_raw.message.str.contains(
        ' ' + str(key) + ' ',
        case=False
)

sms_raw['allcaps'] = sms_raw.message.str.isupper()
sms_raw['spam'] = (sms_raw['spam'] == 'spam')
data = sms_raw[keywords + ['allcaps']]
target = sms_raw['spam']

from sklearn.naive_bayes import BernoulliNB
bnb = BernoulliNB()
y_pred = bnb.fit(data, target).predict(data)

# Display our results.
print("Number of mislabeled points out of a total {} points : {}".format(
    data.shape[0],
    (target != y_pred).sum()
))

#results
Number of mislabeled points out of a total 5572 points : 604
```

Since 5572 - 604 = *4968* and 1 - (604/5572) = *0.8916008614501076* we have gotten the desired results.

The second part is to generate the confusion matrix by hand.  To do so we need 4 numbers.

A false positive (ones that should be selected but aren't) = (Total unselected) - (Correctly unselected)
This is: 55 =  4825 - 4770

A false negative (in which one that shouldn't be selected is selected) =  (Total Selected) -  (Correctly Selected)
This is: 549 = 747 - 198

Sensitivity (percentage of correctly selected) = (Correctly selected) / (Total selected)
This is .27 = 198 / 747

Specificity (percentage of correctedly unselected) = (Correctly unselected) / (Total unselected)
This is 99% = 4770 / 4825

(1 - .27) = incorrectly selected % = 549