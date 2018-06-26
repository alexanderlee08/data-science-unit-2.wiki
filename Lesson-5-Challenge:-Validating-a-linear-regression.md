Taking the previous code, I modified it to include a cross validizer so that it decides which features to select based on the highest cross-validation score.

```python
highest_cv_score = 0
rsquared_adj = 0
j_index = list()

df_shuffle = df.sample(frac=1)
df_c = df_shuffle[df_shuffle.index % 5 != 0].copy(deep=True)
df_v = df_shuffle[df_shuffle.index % 5 == 0].copy(deep=True) 
Y = df_c['Population'].values.reshape(-1, 1)

for i, row in enumerate(df_c.columns[2:]):
    here = row
    x = df_c[row]
    j_index.append(list()) 
    for j, row2 in enumerate(df_c.columns[i:]):
        if ((row2 != 'City') & (row2 != 'Population') & (row2 != row)):
            here += ", " + row2
            x = sm.tools.tools.add_constant(df_c[row2])
            model = sm.formula.api.OLS(df_c['Population'], x.astype(float)).fit()
            regr = linear_model.LinearRegression()
            X = df_c[highest.split(', ')]
            model2 = regr.fit(X, Y)
            cv_score = cross_val_score(model2, df_c[highest.split(', ')], df_c['Population'], cv=5)        
            j_index[i].append(np.mean(cv_score))
            if (np.mean(cv_score) > highest_cv_score):
                    highest = here
                    rsquared_adj = model.rsquared_adj
                    highest_cv_score = np.mean(cv_score)
                    
            #print(here)
print(highest + " "  + str(rsquared_adj))
#df[highest.split(', ')]
#print(df[highest.split(', ')])
print(highest_cv_score)

#results
Violent_crime, Murder 0.9879306423390621
0.6603112801226987
```

To test this, we can run this on the validation data.

```python
regr = linear_model.LinearRegression()
Y = df_v['Population'].values.reshape(-1, 1)
X = df_v[['Violent_crime', 'Murder']] # 'Rape_revised', 'Rape_legacy', 'Robbery', 'Aggrevated_assault', 'Property_crime', 'Burglary', 'Larceny_theft']]
model = regr.fit(X, Y)
print('\nCoefficients: \n', regr.coef_)
print('\nIntercept: \n', regr.intercept_)
print('\nR-squared:')
print(regr.score(X, Y))

result = sm.formula.api.ols(formula="Population ~ Violent_crime + Murder", data=df_v).fit()
print('\nR-squared:' + str(result.rsquared))
print('\nAdj R-squared:' + str(result.rsquared_adj))
print(np.mean(cross_val_score(model, df_v[['Violent_crime', 'Murder']], df_v['Population'], cv=5)))   

#result
0.8674434132728386
0.47733246949540187

Coefficients: 
 [[  58.25850599 1622.45896146]]

Intercept: 
 [10440.49868285]

R-squared:
0.9166827426964602

R-squared:0.9166827426964602

Adj R-squared:0.9141956603888919
0.5656067216122137
```

These are pretty good results.  The adjusted r squared for both is in the 90th percentile and the cross validation is only different by about 10%.

With this in mind, I import another data set, NYC at a different year, scrub it and then run it through to see if it gets the same result.

```python
df2 = pd.read_csv("Google Drive/Python/FBIcrime-2014.csv", skipfooter=7, skiprows=5, names=['Population', 'Violent_crime', 'Murder', 'Rape_revised', 'Rape_legacy', 'Robbery', 'Aggrevated_assault', 'Property_crime', 'Burglary', 'Larceny_theft', 'Motor_vehicle_theft', 'Arson'], dtype=str, engine='python', index_col=None)

df2['Murder'] = df2['Murder'].apply(lambda x: float(x.replace(',', '')))
df2['Violent_crime'] = df2['Violent_crime'].apply(lambda x: float(x.replace(',', '')))
df2['Population'] = df2['Population'].apply(lambda x: float(x.replace(',', '')))
df2['Burglary'] = df2['Burglary'].apply(lambda x: float(x.replace(',', '')))
df2['Larceny_theft'] = df2['Larceny_theft'].apply(lambda x: float(x.replace(',', '')))
df2['Rape_legacy'] = df2['Rape_legacy'].apply(lambda x: float(x.replace(',', '')))
df2['Rape_revised'] = df2['Rape_revised'].apply(lambda x: float(x.replace(',', '')))
df2['Property_crime'] = df2['Property_crime'].apply(lambda x: float(x.replace(',', '')))
df2['Aggrevated_assault'] = df2['Aggrevated_assault'].apply(lambda x: float(x.replace(',', '')))
df2['Robbery'] = df2['Robbery'].apply(lambda x: float(x.replace(',', '')))
df2.fillna(0, inplace=True)

#print(df2['Population'])

regr = linear_model.LinearRegression()
Y = df2['Population'].values.reshape(-1, 1)
X = df2[['Violent_crime', 'Murder']] # 'Rape_revised', 'Rape_legacy', 'Robbery', 'Aggrevated_assault', 'Property_crime', 'Burglary', 'Larceny_theft']]
model3 = regr.fit(X, Y)

# Inspect the results.
print('\nCoefficients: \n', regr.coef_)
print('\nIntercept: \n', regr.intercept_)
print('\nR-squared:')
print(regr.score(X, Y))

result = sm.formula.api.ols(formula="Population ~ Violent_crime + Murder", data=df2).fit()
print('\nR-squared:' + str(result.rsquared))
print('\nAdj R-squared:' + str(result.rsquared_adj))
print(np.mean(cross_val_score(model3, df2[['Violent_crime', 'Murder']], df2['Population'], cv=5)))

#results
Coefficients: 
 [[ 5.0845034  22.13987495]]

Intercept: 
 [-35.55336658]

R-squared:
0.995245198653365

R-squared:0.9952451986533651

Adj R-squared:0.9952192161323453
-0.2667048319455345
```

There is a dramatic difference since the adjusted r squared shows here that the independent features fit the dependent features, yet the cross validation data suggests otherwise, as the model cannot work on smaller portions of this new dataset.

