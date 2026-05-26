import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#PRE PROCESSING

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

#EXPLORING DATA ANALYSIS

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

#FEATURE ENGINEERING

#average of technical skills
df['technical_skills']=(df['python_skill']+df['ml_skill']+df['dsa_skill']+df['web_dev_skill'])/4
df.head()

#salary per month
df['salary_per_month']=df['salary_lpa']*12
df.tail()

#average of soft skills
df['soft_skills']=(df['aptitude_score']+df['communication_score']+df['resume_score'])/3
df['soft_skills'].describe()

#skill academic ratio
df['skill_academic_ratio']=df['technical_skills']/df['cgpa']

#experience score
df['experience_score']=(df['internships']*2+df['projects'])

#MODEL

X = df[['technical_skills','experience_score','salary_per_month','skill_academic_ratio', 'soft_skills']]
y = df['placed']
X = pd.get_dummies(X, drop_first=True)

#Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#train a model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

#prediction
y_pred=model.predict(X_test)

#testing accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

#RMSE and R2
from sklearn.metrics import r2_score, mean_squared_error

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("R²:", r2)
print("RMSE:", rmse)

