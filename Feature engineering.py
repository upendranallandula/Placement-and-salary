import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#data importing
df=pd.read_csv('Placement salary.csv')

#average of technical skills
df['technical_skills']=(df['python_skill']+df['ml_skill']+df['dsa_skill']+df['web_dev_skill'])/4
df.head()

#salary per month
df['salary_per month']=df['salary_lpa']*12
df.tail()

#average of soft skills
df['soft_skills']=(df['aptitude_score']+df['communication_score']+df['resume_score'])/3
df['soft_skills'].describe()

#skill academic ratio
df['skill_academic_ratio']=df['technical_skills']/df['cgpa']

#experience score
df['experience_score']=(df['internships']*2+df['projects'])
