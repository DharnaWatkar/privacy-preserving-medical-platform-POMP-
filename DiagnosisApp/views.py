from django.shortcuts import render
from django.template import RequestContext
from django.contrib import messages
from django.http import HttpResponse
from django.conf import settings
import os
import io
import base64
import matplotlib.pyplot as plt
import os
import pymysql
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from Homomorphic import encryptData, encryptTestData #class to encrypt data using homomorphic
import timeit
from sklearn.metrics import precision_score, recall_score, f1_score

global username, dataset, label_encoder, labels, rf_cls, scaler, bloom, X, Y
original_time = []
accelerated_time = []
accuracy = []
precision = []
recall = [] 
fscore = []

#function to calculate all metrics
def calculateMetrics(algorithm, predict, y_test):
    a = (accuracy_score(y_test,predict)*100)
    p = (precision_score(y_test, predict,average='macro') * 100)
    r = (recall_score(y_test, predict,average='macro') * 100)
    f = (f1_score(y_test, predict,average='macro') * 100)
    a = round(a, 3)
    p = round(p, 3)
    r = round(r, 3)
    f = round(f, 3)
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

def Graph(request):
    if request.method == 'GET':
        global original_time, accelerated_time
        index = []
        for i in range(len(original_time)):
            index.append((i+1))
        plt.plot(index, original_time, marker='o', label='Original Computation')
        plt.plot(index, accelerated_time, marker='o', label='Accelerated Computation')
        plt.title("Healthcare Original & Accelerated Computation Time Graph")
        plt.xlabel("Number of Questions")
        plt.ylabel("Runtime (Seconds)")
        plt.legend()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        plt.clf()
        plt.cla()
        context= {'data':"Healthcare Original & Accelerated Computation Time Graph", 'img': img_b64}
        return render(request, 'AdminScreen.html', context)

def PredictAction(request):
    if request.method == 'POST':
        global original_time, accelerated_time
        global dataset, labels, scaler, bloom, label_encoder, X, Y, rf_cls
        age = request.POST.get('t1', False)
        gender = request.POST.get('t2', False)
        symptom = request.POST.get('t3', False)
        heart = request.POST.get('t4', False)
        temp = request.POST.get('t5', False)
        bp = request.POST.get('t6', False)
        testData = []
        testData.append([int(age.strip()), gender, symptom, int(heart.strip()), float(temp), bp])
        testData = pd.DataFrame(testData, columns=['Age','Gender','Symptom','Heart_Rate_bpm','Body_Temperature','Blood_Pressure'])
        for i in range(len(label_encoder)-1):#label encoding from non-numeric to numeric
            le = label_encoder[i]
            testData[le[0]] = pd.Series(le[1].transform(testData[le[0]].astype(str)))#encode all str columns to numeric
        testData.fillna(0, inplace = True)#replace misisng values with mean    
        testData = testData.values
        start = timeit.default_timer()
        original, blooms = encryptData(testData, "test")
        end = timeit.default_timer()
        original_time.append((end - start))
        start = timeit.default_timer()
        accelerate = encryptTestData(testData, bloom)
        end = timeit.default_timer()
        accelerated_time.append([end - start])
        testData = scaler.transform(accelerate)
        predict = rf_cls.predict(testData)
        predict = predict[0]
        predict = labels[predict]
        output = "Predicted Prediagnosis = <font size=4 color=blue>"+predict+"</font>"
        context= {'data': output}
        return render(request, 'UserScreen.html', context)

def Predict(request):
    if request.method == 'GET':
        data = pd.read_csv("Dataset/disease_diagnosis.csv")
        gender = np.unique(data['Gender']).ravel()
        symptom = np.unique(data['Symptom']).ravel()
        bp = np.unique(data['Blood_Pressure']).ravel()
        output = '<tr><td><font size="3" color="black">Age</td><td><input type="number" name="t1" size="15"/></td></tr>'
        output += '<tr><td><font size="3" color="black">Gender</td><td><select name="t2">'
        for i in range(len(gender)):
            output += '<option value="'+gender[i]+'">'+gender[i]+'</option>'
        output += '</select></td></tr>'
        output += '<tr><td><font size="3" color="black">Symptom</td><td><select name="t3">'
        for i in range(len(symptom)):
            output += '<option value="'+symptom[i]+'">'+symptom[i]+'</option>'
        output += '</select></td></tr>'
        output += '<tr><td><font size="3" color="black">Heart&nbsp;Rate</td><td><input type="number" name="t4" size="15"/></td></tr>'
        output += '<tr><td><font size="3" color="black">Body&nbsp;Temperature</td><td><input type="text" name="t5" size="15"/></td></tr>'
        output += '<tr><td><font size="3" color="black">Blood&nbsp;Pressure</td><td><select name="t6">'
        for i in range(len(bp)):
            output += '<option value="'+bp[i]+'">'+bp[i]+'</option>'
        output += '</select></td></tr>'
        context= {'data1': output}
        return render(request, 'Predict.html', context)    

def TrainModel(request):    
    if request.method == 'GET':
        global dataset, labels, scaler, bloom, label_encoder, X, Y, rf_cls
        global accuracy, precision, recall, fscore, conf_matrix
        scaler = MinMaxScaler((0,1))
        X = scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
        data = np.load("model/data.npy", allow_pickle=True)
        X_train, X_test, y_train, y_test = data
        lr_cls = LogisticRegression()
        lr_cls.fit(X_train, y_train)
        predict = lr_cls.predict(X_test)
        calculateMetrics("Propose Logistic Regression", predict, y_test)
        rf_cls = RandomForestClassifier()
        rf_cls.fit(X_train, y_train)
        predict = rf_cls.predict(X_test)
        calculateMetrics("Extension Random Forest", predict, y_test)
        conf_matrix = confusion_matrix(predict, y_test)
        output='<table border=1 align=center width=100%><tr><th><font size="3" color="black">Algorithm Name</th><th><font size="3" color="black">Accuracy</th>'
        output += '<th><font size="3" color="black">Precision</th><th><font size="3" color="black">Recall</th><th><font size="3" color="black">FSCORE</th></tr>'
        algorithms = ['Propose Logistic Regression', 'Extension Random Forest']
        for i in range(len(algorithms)):
            output += '<td><font size="3" color="black">'+algorithms[i]+'</td><td><font size="3" color="black">'+str(accuracy[i])+'</td><td><font size="3" color="black">'+str(precision[i])+'</td>'
            output += '<td><font size="3" color="black">'+str(recall[i])+'</td><td><font size="3" color="black">'+str(fscore[i])+'</td></tr>'
        output+= "</table></br>"
        figure, axis = plt.subplots(nrows=1, ncols=2,figsize=(10, 3))#display original and predicted segmented image
        axis[0].set_title("Random Forest Confusion Matrix Graph")
        axis[1].set_title("All Algorithms Performance Graph")
        ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="viridis" ,fmt ="g", ax=axis[0]);
        ax.set_ylim([0,len(labels)])    
        df = pd.DataFrame([['Logistic Regression','Accuracy',accuracy[0]],['Logistic Regression','Precision',precision[0]],['Logistic Regression','Recall',recall[0]],['Logistic Regression','FSCORE',fscore[0]],
                           ['Random Forest','Accuracy',accuracy[1]],['Random Forest','Precision',precision[1]],['Random Forest','Recall',recall[1]],['Random Forest','FSCORE',fscore[1]],
                          ],columns=['Parameters','Algorithms','Value'])
        df.pivot("Parameters", "Algorithms", "Value").plot(kind='bar', ax=axis[1])  
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        plt.clf()
        plt.cla()
        context= {'data':output, 'img': img_b64}
        return render(request, 'AdminScreen.html', context)

def EncryptDataset(request):    
    if request.method == 'GET':
        global dataset, labels, scaler, bloom, label_encoder, X, Y
        label_encoder = []
        columns = dataset.columns
        types = dataset.dtypes.values
        for j in range(len(types)):
            name = types[j]
            if name == 'object': #finding column with object type
                le = LabelEncoder()
                dataset[columns[j]] = pd.Series(le.fit_transform(dataset[columns[j]].astype(str)))#encode all str columns to numeric
                label_encoder.append([columns[j], le])
        dataset.fillna(0, inplace = True)
        Y = dataset['Diagnosis'].ravel()
        Y = Y.astype('int')
        dataset.drop(['Diagnosis'], axis = 1,inplace=True)
        X = dataset.values
        X, bloom = encryptData(X, "train")
        output='<table border=1 align=center width=100%><tr>'
        for i in range(len(columns)):
            output+='<th><font size="3" color="black">'+columns[i]+'</th>'
        output += '</tr>'
        for i in range(0, 100):
            output += '<tr>'
            for j in range(len(X[i])):
                output += '<td><font size="3" color="black">'+str(X[i,j])+'</td>'
            output += '<td><font size="3" color="black">'+str(Y[i])+'</td>'    
            output += '</tr>'    
        output+= "</table></br></br></br></br></br>"        
        context= {'data':output}
        return render(request, 'AdminScreen.html', context)

def LoadDataset(request):    
    if request.method == 'GET':
        global dataset, labels
        dataset = pd.read_csv("Dataset/disease_diagnosis.csv")
        labels, count = np.unique(dataset['Diagnosis'], return_counts=True)
        output = '<font size="3" color="black">Healthcare Monitoring Dataset Loaded</font><br/>'
        output += '<font size="3" color="blue">Total records found in Dataset = '+str(dataset.shape[0])+'</font><br/>'
        output += '<font size="3" color="blue">Different Diagnosis Class Labels found in Dataset = '+str(labels)+'</font><br/><br/><br/>'
        columns = dataset.columns
        data = dataset.values
        output+='<table border=1 align=center width=100%><tr>'
        for i in range(len(columns)):
            output+='<th><font size="3" color="black">'+columns[i]+'</th>'
        output += '</tr>'
        for i in range(0, 100):
            output += '<tr>'
            for j in range(len(data[i])):
                output += '<td><font size="3" color="black">'+str(data[i,j])+'</td>'
            output += '</tr>'    
        output+= "</table></br></br></br></br></br>"        
        context= {'data':output}
        return render(request, 'AdminScreen.html', context)

def RegisterAction(request):
    if request.method == 'POST':
        global username
        username = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        contact = request.POST.get('t3', False)
        email = request.POST.get('t4', False)
        address = request.POST.get('t5', False)
        
        output = "none"
        con = pymysql.connect(host='127.0.0.1',port = 3306,user = 'root', password = 'root', database = 'pomp',charset='utf8')
        with con:
            cur = con.cursor()
            cur.execute("select username FROM register")
            rows = cur.fetchall()
            for row in rows:
                if row[0] == username:
                    output = username+" Username already exists"
                    break                
        if output == "none":
            db_connection = pymysql.connect(host='127.0.0.1',port = 3306,user = 'root', password = 'root', database = 'pomp',charset='utf8')
            db_cursor = db_connection.cursor()
            student_sql_query = "INSERT INTO register(username,password,contact,email,address) VALUES('"+username+"','"+password+"','"+contact+"','"+email+"','"+address+"')"
            db_cursor.execute(student_sql_query)
            db_connection.commit()
            print(db_cursor.rowcount, "Record Inserted")
            if db_cursor.rowcount == 1:
                output = "Signup process completed. Login to perform Healthcare Prediagnosis"
        context= {'data':output}
        return render(request, 'Register.html', context)    

def AdminLoginAction(request):
    global username
    if request.method == 'POST':
        global username
        status = "none"
        users = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        if users == 'admin' and password == "admin":
            context= {'data':'Welcome '+users}
            return render(request, "AdminScreen.html", context)
        else:
            context= {'data':'Invalid username'}
            return render(request, 'AdminLogin.html', context)

def UserLoginAction(request):
    global username
    if request.method == 'POST':
        global username
        status = "none"
        users = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        con = pymysql.connect(host='127.0.0.1',port = 3306,user = 'root', password = 'root', database = 'pomp',charset='utf8')
        with con:
            cur = con.cursor()
            cur.execute("select username,password FROM register")
            rows = cur.fetchall()
            for row in rows:
                if row[0] == users and row[1] == password:
                    username = users
                    status = "success"
                    break
        if status == 'success':
            context= {'data':'Welcome '+username}
            return render(request, "UserScreen.html", context)
        else:
            context= {'data':'Invalid username'}
            return render(request, 'UserLogin.html', context)

def UserLogin(request):
    if request.method == 'GET':
       return render(request, 'UserLogin.html', {})

def AdminLogin(request):
    if request.method == 'GET':
       return render(request, 'AdminLogin.html', {})    

def index(request):
    if request.method == 'GET':
       return render(request, 'index.html', {})

def Register(request):
    if request.method == 'GET':
       return render(request, 'Register.html', {})
