import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus']=False
import time

# 返回数据特征集以及数据标签集
def loaddataset(filepath):
    data = pd.read_csv(filepath)
    data1 = np.asarray(data.loc[:, 'age':'thal']).tolist()
    data2 = np.asarray(data.loc[:, 'target'])
    data2 = data2.reshape((297 , 1)).tolist()
    # data1 = np.asarray(data.loc[:, 'one':'two']).tolist()
    # data2 = np.asarray(data.loc[:, 'label'])
    # data2 = data2.reshape((100, 1)).tolist()
    # print(data1)
    # print(data2)
    return data1, data2  # 列表


# x为输入层神经元个数，y为隐层神经元个数，z输出层神经元个数
# 本例的x,y=len(dataset[0])，z=1
def parameter_initialization(x, y, z):
    # 隐层阈值
    value1 = np.random.randint(-5, 5, (1, y)).astype(np.float64)  # 随机生成（-5，5）之间的整数组成（1，y）的数组，然后再将其转为浮点数显示
    # 输出层阈值
    value2 = np.random.randint(-5, 5, (1, z)).astype(np.float64)
    # 输入层与隐层的连接权重
    weight1 = np.random.randint(-5, 5, (x, y)).astype(np.float64)
    # 隐层与输出层的连接权重
    weight2 = np.random.randint(-5, 5, (y, z)).astype(np.float64)

    return weight1, weight2, value1, value2


# 创建激活函数sigmoid
def sigmoid(x):
    return 1.0 / (1 + np.exp(-x))


def trainning(dataset, labelset, weight1, weight2, value1, value2):
    # x为步长
    x = 0.001  # 学习率
    et = []
    for i in range(len(dataset)):  # 依次读取数据特征集中的元素，一个元素即为一个样本所含有的所有特征数据
        # 输入数据
        inputset = np.mat(dataset[i]).astype(np.float64)  # 每次输入一个样本，将样本的特征转化为矩阵，以浮点数显示
        # 真实标签
        outputset = np.mat(labelset[i]).astype(np.float64)  # 输入样本所对应的标签
        # 隐层输入，wx
        input1 = np.dot(inputset, weight1).astype(np.float64)
        # 隐层输出，减去阈值，代入激活函数
        output2 = sigmoid(input1 - value1).astype(np.float64)
        # 输出层输入，由隐层的输出
        input2 = np.dot(output2, weight2).astype(np.float64)
        # 输出层输出
        output3 = sigmoid(input2 - value2).astype(np.float64)

        # 更新公式由矩阵运算表示
        a = np.multiply(output3, 1 - output3)  # 输出层激活函数求导后的式子
        g = np.multiply(a, outputset - output3)  # 实际标签和预测标签差
        et.append(g[0][0])
        b = np.dot(g, np.transpose(weight2))
        c = np.multiply(output2, 1 - output2)  # 隐层输出激活函数求导后的式子
        e = np.multiply(b, c)

        value1_change = -x * e
        value2_change = -x * g
        weight1_change = x * np.dot(np.transpose(inputset), e)
        weight2_change = x * np.dot(np.transpose(output2), g)

        # 更新参数，权重与阈值的迭代公式
        value1 += value1_change
        value2 += value2_change
        weight1 += weight1_change
        weight2 += weight2_change
    return weight1, weight2, value1, value2, np.mean(et)


def testing(dataset1, labelset1, weight1, weight2, value1, value2):
    # 记录预测正确的个数
    rightcount = 0
    for i in range(len(dataset1)):
        # 计算每一个样例的标签通过上面创建的神经网络模型后的预测值
        inputset = np.mat(dataset1[i]).astype(np.float64)
        output2 = sigmoid(np.dot(inputset, weight1) - value1)
        output3 = sigmoid(np.dot(output2, weight2) - value2)
        # 确定其预测标签
        if output3 > 0.5:
            flag = 1
        else:
            flag = 0
        if labelset1[i][0] == flag:
            rightcount += 1
        # 输出预测结果
        print("预测为:", flag, " 实际为" , labelset1[i])
    # 返回正确率
    return rightcount / len(dataset1)


def main():
    path = r"D:\作业\大三\机器学习\Heart-Disease-Data-Set-main\UCIHeart.csv"
    data, label = loaddataset(path)
    np.random.seed(120)  # 使用相同的seed，保证输入特征和标签一一对应
    np.random.shuffle(data)
    np.random.seed(120)
    np.random.shuffle(label)
    # 将打乱后的数据集分割为训练集和测试集，测试集为后50行
    x_train = data[:-50]
    y_train = label[:-50]
    x_test = data[-50:]
    y_test = label[-50:]
    # print(y_test)
    # # 得到初始化的待估参数的值
    weight1, weight2, value1, value2 = parameter_initialization(len(x_train[0]), len(x_train[0]), 1)
    start = time.perf_counter()
    # error = []
    for i in range(3000):
        # 获得对所有训练样本训练迭代一次后的待估参数
        weight1, weight2, value1, value2, e = trainning(x_train, y_train, weight1, weight2, value1, value2)
        # if i%100 ==0:
        #     error.append(e)
    end = time.perf_counter()
    # 对测试样本进行测试，并且得到正确率
    rate = testing(x_test, y_test, weight1, weight2, value1, value2)
    print("正确率为%f" % (rate))
    print("运行时间：", end - start)
    c = np.arange(0, 15, 1)
    # plt.xlabel("迭代次数/100")
    # plt.ylabel("误差")
    # plt.title("BP")
    # plt.plot(c, error, linewidth=0.7)
    # plt.ylim((-1, 1))
    # plt.xlim((0, 15))
    # plt.show()


if __name__ == '__main__':
    main()
