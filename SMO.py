from numpy import *
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus']=False
import time


def loaddataset(filepath):
    data = pd.read_csv(filepath)
    data1 = asarray(data.loc[:, 'one':'two']).tolist()
    data2 = asarray(data.loc[:, 'label'])
    data2 = data2.tolist()
    return data1, data2  # 列表


def selectJrand(i, m):
    j = i
    while j == i:
        j = int(random.uniform(0, m))
    return j


def clipAlpha(aj, H, L):
    if aj > H:
        aj = H
    if L > aj:
        aj = L
    return aj


def smo(dataMatIn, classLabels, C, toler, maxIter):
    dataMatrix = mat(dataMatIn)
    labelMat = mat(classLabels).transpose()
    m, n = shape(dataMatrix)
    b = 0
    alphas = mat(zeros((m, 1)))
    # 没有任何alpha改变的情况下遍历数据的次数
    iter = 0
    errors = []
    while (iter < maxIter):
        error = []
        for i in range(m):
            # 我们预测的类别 y = w^Tx[i]+b; w = Σ(1~n) a[n]*lable[n]*x[n]
            fXi = float(multiply(alphas, labelMat).T*(dataMatrix*dataMatrix[i, :].T)) + b
            # 预测结果与真实结果比对，计算误差Ei
            Ei = fXi - float(labelMat[i])
            error.append(Ei)
            # 表示发生错误的概率: labelMat[i]*Ei 如果超出了 toler，才需要优化
            if ((labelMat[i]*Ei < -toler) and (alphas[i] < C)) or ((labelMat[i]*Ei > toler) and (alphas[i] > 0)):
                # 如果满足优化的条件，我们就随机选取非i的一个点，进行优化比较
                j = selectJrand(i, m)
                # 预测j的结果
                fXj = float(multiply(alphas, labelMat).T*(dataMatrix*dataMatrix[j, :].T)) + b
                Ej = fXj - float(labelMat[j])
                alphaIold = alphas[i].copy()
                alphaJold = alphas[j].copy()

                # L和H用于将alphas[j]调整到0-C之间
                # labelMat[i] != labelMat[j] 表示异侧，就相减，否则是同侧，就相加。
                if (labelMat[i] != labelMat[j]):
                    L = max(0, alphas[j] - alphas[i])
                    H = min(C, C + alphas[j] - alphas[i])
                else:
                    L = max(0, alphas[j] + alphas[i] - C)
                    H = min(C, alphas[j] + alphas[i])
                # 如果相同，说明alpha[j]不在范围[0,C],就没法优化了
                if L == H:
                    continue

                # eta是alphas[j]的最优修改量，如果eta==0，需要退出for循环的当前迭代过程
                eta = 2.0 * dataMatrix[i, :]*dataMatrix[j, :].T - dataMatrix[i, :]*dataMatrix[i, :].T - dataMatrix[j, :]*dataMatrix[j, :].T
                if eta == 0:
                    continue
                # 计算出一个新的alphas[j]值
                alphas[j] -= labelMat[j]*(Ei - Ej)/eta
                # 并使用辅助函数，以及L和H对其进行调整
                alphas[j] = clipAlpha(alphas[j], H, L)
                # 检查alpha[j]是否只是轻微的改变，如果是的话，就退出for循环。
                if (abs(alphas[j] - alphaJold) < 0.0001):
                    continue
                # 然后alphas[i]和alphas[j]同样进行改变，虽然改变的大小一样，但是改变的方向正好相反
                alphas[i] += labelMat[j]*labelMat[i]*(alphaJold - alphas[j])
                # 在对alpha[i], alpha[j] 进行优化之后，给这两个alpha值设置一个常数b。
                # w= Σ[1~n] ai*yi*xi => b = yj- Σ[1~n] ai*yi(xi*xj)
                b1 = b - Ei- labelMat[i]*(alphas[i]-alphaIold)*dataMatrix[i, :]*dataMatrix[i, :].T - labelMat[j]*(alphas[j]-alphaJold)*dataMatrix[i, :]*dataMatrix[j, :].T
                b2 = b - Ej- labelMat[i]*(alphas[i]-alphaIold)*dataMatrix[i, :]*dataMatrix[j, :].T - labelMat[j]*(alphas[j]-alphaJold)*dataMatrix[j, :]*dataMatrix[j, :].T
                if (0 < alphas[i]) and (C > alphas[i]):
                    b = b1
                elif (0 < alphas[j]) and (C > alphas[j]):
                    b = b2
                else:
                    b = (b1 + b2)/2.0
        if iter%100 ==0:
            errors.append(mean(error))
        iter = iter+1
        # print("iteration number: %d" % iter)
    return b, alphas, errors

def plotfig_SVM(xMat, yMat, ws, b, alphas):
    """
    参考地址:
       http://blog.csdn.net/maoersong/article/details/24315633
       http://www.cnblogs.com/JustForCS/p/5283489.html
       http://blog.csdn.net/kkxgx/article/details/6951959
    """

    xMat = mat(xMat)
    yMat = mat(yMat)

    # b原来是矩阵，先转为数组类型后其数组大小为（1,1），所以后面加[0]，变为(1,)
    b = array(b)[0]
    fig = plt.figure()
    ax = fig.add_subplot(111)

    # 注意flatten的用法
    ax.scatter(xMat[:, 0].flatten().A[0], xMat[:, 1].flatten().A[0])

    # x最大值，最小值根据原数据集dataArr[:, 0]的大小而定
    x = arange(-3.0, 3.0, 0.1)

    # 根据x.w + b = 0 得到，其式子展开为w0.x1 + w1.x2 + b = 0, x2就是y值
    y = (-b-ws[0, 0]*x)/ws[1, 0]
    ax.plot(x, y)

    for i in range(shape(yMat[0, :])[1]):
        if yMat[0, i] > 0:
            ax.plot(xMat[i, 0], xMat[i, 1], 'co')
        else:
            ax.plot(xMat[i, 0], xMat[i, 1], 'go')

    # 找到支持向量，并在图中标红
    for i in range(50):
        if alphas[i] > 0.0:
            ax.plot(xMat[i, 0], xMat[i, 1], 'ro')
    plt.show()

#  基于alpha计算w值
def calcWs(alphas, dataArr, classLabels):
    X = mat(dataArr)
    labelMat = mat(classLabels).transpose()
    m, n = shape(X)
    w = zeros((n, 1))
    for i in range(m):
        w += multiply(alphas[i] * labelMat[i], X[i, :].T)
    return w


def test(data, label, w, b):
    data = mat(data)
    y = data*w + b
    m, n = shape(y)
    rightcount = 0
    for i in range(m):
        if y[i][0] > 0:
            flag = 1
        else:
            flag = -1
        if label[i] == flag:
            rightcount += 1
        # 输出预测结果
        print("预测为:", flag, " 实际为", label[i])
        # 返回正确率
    return rightcount / m


def main():
    path = r"D:\作业\大三\机器学习\Heart-Disease-Data-Set-main\two_svm.csv"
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
    start = time.perf_counter()
    b, alpha, error= smo(x_train, y_train, 0.6,0.001, 500)
    w = calcWs(alpha, x_train, y_train)
    end = time.perf_counter()
    print('b=', b)
    print(w)
    rate = test(x_test, y_test, w, b)
    print("正确率为%f" % (rate))
    print("运行时间：", end - start)
    plotfig_SVM(data, label, w, b, alpha)

    c = arange(0, 15, 1)
    # plt.xlabel("迭代次数/100")
    # plt.ylabel("误差")
    # plt.title("SMO")
    # plt.plot(c, error, linewidth=0.7)
    # plt.ylim((-2, 2))
    # plt.xlim((0, 15))
    # plt.show()


if __name__ == "__main__":
    main()

