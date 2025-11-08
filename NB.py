import math
import pandas as pd
from numpy import *

def loaddataset(filepath):
    data = pd.read_csv(filepath)
    data1 = mat(asarray(data.loc[:, 'Clump':'Mitoses']))
    data2 = asarray(data.loc[:, 'Class'])
    data2 = data2.tolist()
    return data1, data2


class NBclassifier():
    def __init__(self):
        self.num = {}  # 两类样本个数
        self.log_class_priors = {}  # 先验概率
        self.m_num = zeros((10, 9))
        self.b_num = zeros((10, 9))

    def fit(self, X, Y):
        # 统计恶性和良性的个数
        self.num['malignant'] = sum(1 for label in Y if label == 4)
        self.num['benign'] = sum(1 for label in Y if label == 2)
        # 统计两类占比
        self.log_class_priors['malignant'] = self.num['malignant']/(self.num['malignant']+self.num['malignant'])
        self.log_class_priors['benign'] = self.num['benign'] / (self.num['benign'] + self.num['benign'])
        # 统计两类中，各属性的个数
        for i in range(X.shape[0]):
            if Y[i]==4:
                for j in range(9):
                    self.m_num[X[i, j]-1, j] += 1
            else:
                for j in range(9):
                    self.b_num[X[i, j]-1, j] += 1

    def predict(self, X):
        result = []
        # 遍历所有的测试集
        for i in range(X.shape[0]):
            log_class_m = 0
            log_class_b = 0
            for j in range(9):
                log_class_m += (self.m_num[X[i, j]-1, j] + 1)/(self.num['malignant'] + 10)
                log_class_b += (self.b_num[X[i, j]-1, j] + 1)/(self.num['benign'] + 10)
            log_class_m += self.log_class_priors['malignant']
            log_class_b += self.log_class_priors['benign']
            # 最后进行预测，如果spam_score > ham_score则标志为1，即垃圾邮件
            if log_class_m > log_class_b:
                result.append(4)
            else:
                result.append(2)

        return result



if __name__ == '__main__':
    path = r"D:\作业\大三\机器学习\breast-cancer-wisconsin.csv"
    dataSet, label = loaddataset(path)
    random.seed(120)  # 使用相同的seed，保证输入特征和标签一一对应
    random.shuffle(dataSet)
    random.seed(120)
    random.shuffle(label)
    m = dataSet.shape[0]
    x_train = dataSet[50:m, :]
    y_train = label[50:m]
    x_test = dataSet[0:50, :]
    y_test = label[0:50]

    classfier = NBclassifier()
    classfier.fit(x_train, y_train)
    re = classfier.predict(x_test)
    num = 0
    for i in range(50):
        if re[i] == y_test[i]:
            num +=1
            print('预测：', re[i], '实际：',y_test[i])
    print('准确率：', num/50)


