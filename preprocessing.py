
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


#import data
df=pd.read_csv('Placement salary.csv')


#check null values
df.isnull().sum()


#drop null values
df.drop(columns=['company_type','job_role'],inplace=True)


#check null values are dropped or not
df.info()


#check duplicate values
df.duplicated().sum()

