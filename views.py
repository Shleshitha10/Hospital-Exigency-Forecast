from django.shortcuts import render
from django.template import RequestContext
from django.contrib import messages
import pymysql
from django.http import HttpResponse
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize
#from imblearn.over_sampling import SMOTE
import pickle

global classifier
global le

with open('model.txt', 'rb') as file:
    classifier = pickle.load(file)
file.close()

def Upload(request):
    if request.method == 'GET':
       return render(request, 'Upload.html', {})

def index(request):
    if request.method == 'GET':
       return render(request, 'index.html', {})

def Predict(request):
    if request.method == 'GET':
       return render(request, 'Predict.html', {})    

def User(request):
    if request.method == 'GET':
       return render(request, 'User.html', {})

def Logout(request):
    if request.method == 'GET':
       return render(request, 'index.html', {})

def Register(request):
    if request.method == 'GET':
       return render(request, 'Register.html', {})

def PredictED(request):
    if request.method == 'POST':
        global classifier
        global le
        
        test = request.POST.get('t1', False)
        query = 'hospital,sex,age,patient_num_hr,arrival_mode,injury,complaint,mental,pain,pain_scale,SBP,DBP,HR,RR,BT,saturation,KTAS_RN,diagnosis,result,KTAS_expert,error_code,stay_min,KTAS_duration_min,mistriage\n'
        query+=test
        f = open("test.csv", "w")
        f.write(query)
        f.close()
        dataset = pd.read_csv('test.csv')
        dataset['arrival_mode'] = dataset['arrival_mode'].astype('str')
        dataset['complaint'] = dataset['complaint'].astype('str')   
        dataset['diagnosis'] = dataset['diagnosis'].astype('str')
        dataset['result'] = dataset['result'].astype('str')
        dataset['error_code'] = dataset['error_code'].astype('str')
        dataset['arrival_mode'] = pd.Series(le.fit_transform(dataset['arrival_mode']))
        dataset['complaint'] = pd.Series(le.fit_transform(dataset['complaint']))
        dataset['diagnosis'] = pd.Series(le.fit_transform(dataset['diagnosis']))
        dataset['result'] = pd.Series(le.fit_transform(dataset['result']))
        dataset['error_code'] = pd.Series(le.fit_transform(dataset['error_code']))
        dataset.fillna(0, inplace = True)
        dataset = dataset.values
        dataset = normalize(dataset)
        predict = classifier.predict(dataset)[0]
        print(predict)
        result = 'ED Admission Not Required'
        if predict == 1:
            result = 'ED Admission Required' 
        print(predict)
        context= {'data':result}
        return render(request, 'Predict.html', context)
    

def UploadDataset(request):    
    if request.method == 'POST' and request.FILES['t1']:
        global classifier
        global le
        le = LabelEncoder()
        dataset = pd.read_csv('dataset.csv')
        dataset['arrival_mode'] = dataset['arrival_mode'].astype('str')
        dataset['complaint'] = dataset['complaint'].astype('str')   
        dataset['diagnosis'] = dataset['diagnosis'].astype('str')
        dataset['result'] = dataset['result'].astype('str')
        dataset['error_code'] = dataset['error_code'].astype('str')
        dataset['arrival_mode'] = pd.Series(le.fit_transform(dataset['arrival_mode']))
        dataset['complaint'] = pd.Series(le.fit_transform(dataset['complaint']))
        dataset['diagnosis'] = pd.Series(le.fit_transform(dataset['diagnosis']))
        dataset['result'] = pd.Series(le.fit_transform(dataset['result']))
        dataset['error_code'] = pd.Series(le.fit_transform(dataset['error_code']))
        dataset.fillna(0, inplace = True)
        dataset = dataset.values
        X = dataset[:,0:dataset.shape[1]-1]
        Y = dataset[:,24]
        X = normalize(X)
        indices = np.arange(X.shape[0])
        np.random.shuffle(indices)
        X = X[indices]
        Y = Y[indices]
        #oversample = SMOTE()
        #X, Y = oversample.fit_resample(X, Y)
        print(X)
        print(Y)
        color = '<font size="" color="white">'
        X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2,random_state=42)
        output='<table border=1 align=center>'
        output+='<tr><th>'+color+'Algorithm Name</th><th>'+color+'Dataset Size</th><th>'+color+'Training Dataset Size(80%)</th><th>'+color+'Testing Dataset Size(20%)</th>'
        output+='<th>'+color+'Accuracy Score</th><th>'+color+'AUC-ROC Score</th></tr>'
        rfc = DecisionTreeClassifier()
        rfc.fit(X_train, y_train)
        predict = rfc.predict(X_test) 
        acc = accuracy_score(y_test,predict)*100
        roc = roc_auc_score(y_test, rfc.predict_proba(X_test)[:, 1])
        print("ro "+str(roc))
        #classifier = rfc
        print(acc)
        
        output+='<tr><td>'+color+'Decision Tree Algorithm</td><td>'+color+str(len(X))+'</td><td>'+color+str(len(X_train))+'</td><td>'+color+str(len(X_test))+'</td>'
        output+='<td>'+color+str(acc)+'</td><td>'+color+str(roc)+'</td></tr>'

        rfc = LogisticRegression()
        rfc.fit(X_train, y_train)
        predict = rfc.predict(X_test) 
        acc = accuracy_score(y_test,predict)*100
        print(acc)
        roc = roc_auc_score(y_test, rfc.predict_proba(X_test)[:, 1])
        print("ro "+str(roc))
        output+='<tr><td>'+color+'Logistic Regression Algorithm</td><td>'+color+str(len(X))+'</td><td>'+color+str(len(X_train))+'</td><td>'+color+str(len(X_test))+'</td>'
        output+='<td>'+color+str(acc)+'</td><td>'+color+str(roc)+'</td></tr>'

        rfc = GradientBoostingClassifier()
        rfc.fit(X_train, y_train)
        predict = rfc.predict(X_test) 
        acc = accuracy_score(y_test,predict)*100
        print(acc)
        roc = roc_auc_score(y_test, rfc.predict_proba(X_test)[:, 1])
        #classifier = rfc
        print("ro "+str(roc))
        output+='<tr><td>'+color+'Gradient Boosting Algorithm</td><td>'+color+str(len(X))+'</td><td>'+color+str(len(X_train))+'</td><td>'+color+str(len(X_test))+'</td>'
        output+='<td>'+color+str(acc)+'</td><td>'+color+str(roc)+'</td></tr>'

        dataset = pd.read_csv('testSamples.txt')
        dataset['arrival_mode'] = dataset['arrival_mode'].astype('str')
        dataset['complaint'] = dataset['complaint'].astype('str')   
        dataset['diagnosis'] = dataset['diagnosis'].astype('str')
        dataset['result'] = dataset['result'].astype('str')
        dataset['error_code'] = dataset['error_code'].astype('str')
        dataset['arrival_mode'] = pd.Series(le.fit_transform(dataset['arrival_mode']))
        dataset['complaint'] = pd.Series(le.fit_transform(dataset['complaint']))
        dataset['diagnosis'] = pd.Series(le.fit_transform(dataset['diagnosis']))
        dataset['result'] = pd.Series(le.fit_transform(dataset['result']))
        dataset['error_code'] = pd.Series(le.fit_transform(dataset['error_code']))
        dataset.fillna(0, inplace = True)
        dataset = dataset.values
        dataset = normalize(dataset)
        predict = classifier.predict(dataset)
        print(predict)
        context= {'data':output}
        return render(request, 'Output.html', context)

        

def UserLogin(request):
    if request.method == 'POST':
      username = request.POST.get('username', False)
      password = request.POST.get('password', False)
      index = 0
      con = pymysql.connect(host='127.0.0.1',port = 3306,user = 'root', password = 'root', database = 'EDPrediction',charset='utf8')
      with con:    
          cur = con.cursor()
          cur.execute("select * FROM register")
          rows = cur.fetchall()
          for row in rows: 
             if row[0] == username and password == row[1]:
                index = 1
                break		
      if index == 1:
       context= {'data':'welcome '+username}
       return render(request, 'UserScreen.html', context)
      else:
       context= {'data':'login failed'}
       return render(request, 'User.html', context)

def Signup(request):
    if request.method == 'POST':
      username = request.POST.get('username', False)
      password = request.POST.get('password', False)
      contact = request.POST.get('contact', False)
      email = request.POST.get('email', False)
      address = request.POST.get('address', False)
      db_connection = pymysql.connect(host='127.0.0.1',port = 3306,user = 'root', password = 'root', database = 'EDPrediction',charset='utf8')
      db_cursor = db_connection.cursor()
      student_sql_query = "INSERT INTO register(username,password,contact,email,address) VALUES('"+username+"','"+password+"','"+contact+"','"+email+"','"+address+"')"
      db_cursor.execute(student_sql_query)
      db_connection.commit()
      print(db_cursor.rowcount, "Record Inserted")
      if db_cursor.rowcount == 1:
       context= {'data':'Signup Process Completed'}
       return render(request, 'Register.html', context)
      else:
       context= {'data':'Error in signup process'}
       return render(request, 'Register.html', context)
