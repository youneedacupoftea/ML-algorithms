from numpy import *
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus']=False
import time

# 返回数据特征集以及数据标签集
def loaddataset(filepath):
    data = pd.read_csv(filepath)
    data1 = mat(asarray(data.loc[:, 'age':'thal']))
    data2 = asarray(data.loc[:, 'target'])
    data2 = mat(data2.reshape((297 , 1)))
    # data1 = mat(asarray(data.loc[:, 'one':'two']))
    # data2 = asarray(data.loc[:, 'label'])
    # data2 = mat(data2.reshape((100 , 1)))
    # print(data1)
    # print(data2)
    return data1, data2  # 矩阵


# 初始化,传入x_train
def initdata(matdata):
    m, n = shape(matdata)
    weights = random.randint(-5, 5, (n+1, 1)).astype(float64) # 初始化权重向量
    dataMat = zeros((m, n+1))
    dataMat[:, 0] = 1
    dataMat[:, 1:] = matdata
    return weights, dataMat  # 初始化权重，系数矩阵


def sigmoid(wx):
    return 1.0 / (1 + exp(-wx))


def train(steps, alpha, dataMat, target, weights):
    e = []
    for k in range(steps):
        # wx
        gradient = dataMat * mat(weights)
        # sigmoid(wx)
        output = sigmoid(gradient)  # logistic function
        errors = target - output  # 计算误差
        if k%100 ==0:
            e.append(mean(errors))
        weights = weights + alpha * dataMat.T * errors  # 梯度下降法
    return weights, e


# 分类函数,传入x_train
def classifier(x_test, y_test, weights):
    m, n =shape(x_test)
    testData = zeros((m, n+1))
    testData[:, 0] = 1
    testData[:, 1:] = x_test
    rightcount = 0
    for i in range(m):
        prob = sigmoid(sum(testData[i] * weights))
        if prob > 0.5:
            flag=1
        else:
            flag=0
        if y_test[i][0] == flag:
            rightcount += 1
        # 输出预测结果
        print("预测为:", flag, " 实际为", y_test[i])
    # 返回正确率
    return rightcount / m


def plotBestFit(dataArr, labelMat, weights):

    n = shape(dataArr)[0]
    xcord1 = [];
    ycord1 = []
    xcord2 = [];
    ycord2 = []
    for i in range(n):
        if int(labelMat[i]) == 1:
            xcord1.append(dataArr[i, 0]);
            ycord1.append(dataArr[i, 1])
        else:
            xcord2.append(dataArr[i, 0]);
            ycord2.append(dataArr[i, 1])
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(xcord1, ycord1, s=30, c='red', marker='s')
    ax.scatter(xcord2, ycord2, s=30, c='green')
    x = arange(-3.0, 3.0, 0.1)
    y = (-weights[0] - weights[1] * x) / weights[2]
    print(x.shape)
    print(y.shape)
    y.resize((60,))
    ax.plot(x, y)
    plt.xlabel('x1');
    plt.ylabel('x2')
    plt.show()

def main():
    path = r"D:\作业\大三\机器学习\Heart-Disease-Data-Set-main\UCIHeart.csv"
    data, label = loaddataset(path)
    random.seed(120)  # 使用相同的seed，保证输入特征和标签一一对应
    random.shuffle(data)
    random.seed(120)
    random.shuffle(label)
    # 将打乱后的数据集分割为训练集和测试集，测试集为后50行
    x_train = data[:-50]
    y_train = label[:-50]
    x_test = data[-50:]
    y_test = label[-50:]

    weights, dataMat = initdata(x_train)
    start = time.perf_counter()
    weights, e = train(2000, 0.001, dataMat, y_train, weights)
    end = time.perf_counter()
    a = classifier(x_test, y_test, weights)
    c = arange(0, 15, 1)
    print("正确率为%f" % (a))
    print("运行时间：", end-start)
    plotBestFit(data,label,weights)
    # plt.xlabel("迭代次数/100")
    # plt.ylabel("误差")
    # plt.title("LR")
    # plt.plot(c,e, linewidth=0.7)
    # plt.ylim((-1, 1))
    # plt.xlim((0, 15))
    # plt.show()


if __name__=="__main__":
    main()

