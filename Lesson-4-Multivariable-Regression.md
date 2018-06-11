Instructions were to load the data on crime and get it ready for

Propertycrime=α+Population+Population2+Murder+Robbery

Murder and Robbery are to 0 or 1.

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

raw = pd.read_csv("Google Drive/Python/FBIcrime.txt", header=None)
#Dropping extra rows
df = raw[5:352]

#Columns are not named properly
df.rename(columns={1: 'Population', 0: 'City', 2: 'Violent_crime', 3: 'Murder', 4: 'Rape_revised', 5: 'Rape_legacy', 6: 'Robbery', 7: 'Aggrevated_assault', 8: 'Property_crime', 9: 'Burglary', 10: 'Larceny_theft', 11: 'Motor_vehicle_theft', 12: 'Arson'}, inplace=True)

#Preparing the columns since everything was imported as a string.
df['Robbery'] = df['Robbery'].apply(lambda x: int(x.replace(',', '')))
df['Murder'] = df['Murder'].apply(lambda x: int(x.replace(',', '')))
df['Robbery_binary'] = df['Robbery'].apply(lambda x: 1 if x > 0 else 0)
df['Murder_binary'] = df['Murder'].apply(lambda x: 1 if x > 0 else 0)
df['Population'] = df['Population'].apply(lambda x: int(x.replace(',', '')))
df['Population2'] = df['Population'] ** 2
```