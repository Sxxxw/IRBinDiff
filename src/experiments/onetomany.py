import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import rcParams
import pylab
from sklearn.metrics import roc_curve,auc
import csv

question_file = "../../dataset/test/test_question/unbalanced_XO.csv"   
result_file = "../../dataset/test/test_question/unbalanced_XO.csv.csv"

recall_list = []

with open(question_file,'r') as qfile, open(result_file,'r') as rfile:
    print(question_file)
    qreader = csv.reader(qfile)
    qdata = [row for row in qreader]
    rreader = csv.reader(rfile)
    rdata = [row for row in rreader]

    MRR = 0
    for rik,row in enumerate(rdata):
        for ik in range(len(row)):
            if ik == 0:
                continue
            x= rdata[rik][ik].split(':')
            if qdata[rik][1] == x[0]:
                #print(1/ik)
                MRR += 1/ik
                break
    print("MRR:",MRR/len(rdata))
    for topk in range(51):
        if topk == 0:
            continue
        recall = 0
        for rik,row in enumerate(rdata):
            for ik in range(topk+1) :
                if ik == 0 :
                    continue
                x = rdata[rik][ik].split(':')
                if qdata[rik][1] == x[0]:
                    recall += 1
                    break
        recall = recall/len(rdata)
        recall_list.append(recall)
print(len(recall_list))
print(recall_list[0], recall_list[9], recall_list[49])
print(recall_list)
