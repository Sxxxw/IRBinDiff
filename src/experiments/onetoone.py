import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import pylab
from sklearn.metrics import roc_curve,auc
import csv
 
question_file = "../../dataset/test/test_question/unbalanced_XC.csv"
result_file = "../../dataset/test/test_question/unbalanced_XC.csv.csv"

y_true = []
y_score = []

with open(question_file,'r') as qfile, open(result_file,'r') as rfile:
    qreader = csv.reader(qfile)
    qdata = [row for row in qreader]
    rreader = csv.reader(rfile)
    rdata = [row for row in rreader]
    for rik,row in enumerate(rdata):
        #print(len(row))
        for ik in range(len(row)):
            if ik == 0:
                continue
            x = rdata[rik][ik].split(':')
            if qdata[rik][1] == x[0] :
                y_true.append(1)
                y_score.append(float(x[1]))
            else:
                y_true.append(0)
                y_score.append(float(x[1]))

y_true = np.array(y_true)
y_score = np.array(y_score)

fpr, tpr, threshold = roc_curve(y_true, y_score)
roc_auc = auc(fpr,tpr) 


print(question_file)
print('roc_auc:', roc_auc)