import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv('Placement salary.csv')


#1
fig = plt.figure(figsize=(10,6))
sns.histplot(df['cgpa'])
plt.title('Students and CGPA')
plt.show()

#2
fig = plt.figure(figsize=(10,6))
sns.countplot(df['branch'])
plt.title('Students in respective branches')
plt.show()

#3
fig =plt.figure(figsize=(10,6))
sns.histplot(df['college_tier'])
plt.title('Students classified by college tier')
plt.show()

#4
fig = plt.figure(figsize=(10,6))
sns.boxplot(x='placed', y='coding_score',data=df)
plt.title('coding score influence on placement')
plt.show()

#5
fig = plt.figure(figsize=(10,6))
sns.boxplot(x='placed', y='cgpa',data=df)
plt.title('CGPA Impact on Placement Outcomes')
plt.show()

#6
fig=plt.figure(figsize=(10,6))
sns.boxplot(x='placed',y='aptitude_score',data=df)
plt.title('Apt score impact on placement')
plt.show()

#7
fig =plt.figure(figsize=(10,6))
sns.scatterplot(x='coding_score',y='salary_lpa',data=df)
plt.title('coding score v salary releationship')
plt.show()

#8
fig =plt.figure(figsize=(10,6))
sns.histplot(x='internships',data=df)
plt.title('Internship vs placement success')
plt.show()

#9
fig =plt.figure(figsize=(10,6))
sns.countplot(hue='placed',x='projects',data=df)
plt.title('projects influence on placement')
plt.show()

#10
fig =plt.figure(figsize=(10,6))
sns.countplot(x='backlogs',data=df)
plt.title('Backlogs vs placement success')
plt.show()
   
#11
fig =plt.figure(figsize=(10,6))
sns.barplot(x='branch', y='salary_lpa', data=df)
plt.title('Comparison of salaries in branches')
plt.show()

#12
fig =plt.figure(figsize=(10,6))
sns.countplot(x='placed',data=df)
plt.title('Placement distribution')
plt.show()

#13
fig = plt.figure(figsize=(12,6))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True)
plt.title('correlation heatmap')
plt.show()
