from numpy import *
import pandas as pd


def loaddataset(filepath):
    data = pd.read_csv(filepath)
    data1 = mat(asarray(data.loc[:, 'Clump':'Mitoses']))
    data2 = asarray(data.loc[:, 'Class'])
    data2 = data2.tolist()
    # data2 = mat(data2.reshape((297, 1)))
    return data1, data2


# 归一化
def autoNorm(dataSet):
    # 计算每种属性的最大值、最小值、范围
    minVals = dataSet.min(0)
    maxVals = dataSet.max(0)
    # Y = (X-Xmin)/(Xmax-Xmin) 极差
    ranges = maxVals - minVals
    normDataSet = zeros(shape(dataSet))
    m = dataSet.shape[0]
    # 生成与最小值之差组成的矩阵
    normDataSet = dataSet - tile(minVals, (m, 1))
    # 将最小值之差除以范围组成矩阵
    normDataSet = normDataSet / tile(ranges, (m, 1))  # element wise divide
    return normDataSet


# 分类
def classify(x_test, dataSet, labels, k):
    dataSetSize = dataSet.shape[0]
    # 距离度量 度量公式为欧氏距离
    diffMat = tile(x_test, (dataSetSize,1)) - dataSet
    sqDiffMat = square(diffMat)
    sqDistances = sqDiffMat.sum(axis=1)
    distances = sqrt(sqDistances)
    # 将距离排序: 从小到大
    sortedDistIndicies = distances.argsort()
    # 选取前K个最短距离， 选取这K个中最多的分类类别
    classCount={}
    for i in range(k):
        sortlist = sortedDistIndicies.tolist()
        sortD = sortlist[i][0]
        voteIlabel = labels[sortD]   # 距离第k近的类别 operator.itemgetter(1)
        classCount[voteIlabel] = classCount.get(voteIlabel, 0) + 1  # 没有这一类，赋值为0
    sortedClassCount = sorted(classCount.items(), key=lambda d:d[1], reverse=True)
    return sortedClassCount[0][0]


# 测试
def test():
    path = r"D:\作业\大三\机器学习\breast-cancer-wisconsin.csv"
    dataSet, label = loaddataset(path)
    # 归一化数据
    # normMat = autoNorm(dataSet)
    normMat = dataSet
    # normMat = dataSet
    random.seed(120)  # 使用相同的seed，保证输入特征和标签一一对应
    random.shuffle(normMat)
    random.seed(120)
    random.shuffle(label)

    m = normMat.shape[0]
    # 设置测试的样本数量
    numTestVecs = 50
    num = 0
    for i in range(numTestVecs):
        # 对数据测试
        classifierResult = classify(normMat[i, :], normMat[numTestVecs:m, :], label[numTestVecs:m],3)
        if classifierResult==label[i]:
            num += 1
        print('预测：', classifierResult, '真实：', label[i])
    print('正确率：',num/numTestVecs)


if __name__ == '__main__':
    test()
