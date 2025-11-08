import matplotlib.pyplot as plt
import numpy as np
from numpy import mat
from sklearn import linear_model
import pandas as pd
from sklearn.decomposition import PCA
plt.rcParams['font.sans-serif']=['SimHei'] #显示中文标签
plt.rcParams['axes.unicode_minus']=False


# 多维线性回归
class LinerRegression():

    def __init__(self, learning_rate=0.0001, max_iter=100, seed=None):
        np.random.seed(seed)
        self.lr = learning_rate
        self.max_iter = max_iter
        self.a = mat(np.random.normal(1, 0.1, size=(2, 1)))  # 13*1
        self.loss_arr = []  # 存每次迭代损失值

    def _f(self, x, a):  # x: 1*13
        """多元线性函数"""
        return x * a

    def predict(self, x=None):
        """预测"""
        if x is None:
            x = self.x
        y_pred = self._f(x, self.a)
        return y_pred

    def loss(self, y_true=None, y_pred=None):
        """损失"""
        if y_true is None or y_pred is None:
            y_true = self.y
            y_pred = self.predict(self.x)
            # print(y_true.shape)
            # print((y_true - y_pred).shape)
            # print(np.mean(np.power(y_true - y_pred, 2)))
        return np.mean(np.power(y_true - y_pred, 2))

    def _calc_gradient(self):
        """梯度"""
        # d_a = np.mean((self.x).T * (self.x * self.a + self.b - self.y))
        # d_b = np.mean(self.x * self.a + self.b - self.y)
        d_a = 2*(self.x).T * (self.x * self.a - self.y)
        print(d_a)
        return d_a

    def _train_step(self):
        """训练频度"""
        d_a = self._calc_gradient()
        self.a = self.a - self.lr * d_a
        return self.a

    def fit(self, x, y):   # x:n*13,y:n*1
        self.x = x
        self.y = y
        for i in range(self.max_iter):
            self._train_step()
            self.loss_arr.append(self.loss())


class LinerRegression2():

    def __init__(self, learning_rate=0.01, max_iter=100, seed=None):
        np.random.seed(seed)
        self.lr = learning_rate
        self.max_iter = max_iter
        self.a = np.random.normal(1, 0.1)
        self.b = np.random.normal(1, 0.1)
        self.loss_arr = []

    def fit(self, x, y):
        self.x = x
        self.y = y
        for i in range(self.max_iter):
            self._train_step()
            self.loss_arr.append(self.loss())

    def _f(self, x, a, b):
        """一元线性函数"""
        return x * a + b

    def predict(self, x=None):
        """预测"""
        if x is None:
            x = self.x
        y_pred = self._f(x, self.a, self.b)
        return y_pred

    def loss(self, y_true=None, y_pred=None):
        """损失"""
        if y_true is None or y_pred is None:
            y_true = self.y
            y_pred = self.predict(self.x)
        return np.mean((y_true - y_pred)**2)

    def _calc_gradient(self):
        """梯度"""
        d_a = np.mean((self.x * self.a + self.b - self.y) * self.x)
        d_b = np.mean(self.x * self.a + self.b - self.y)
        # print(d_a, d_b)
        return d_a, d_b

    def _train_step(self):
        """训练频度"""
        d_a, d_b = self._calc_gradient()
        self.a = self.a - self.lr * d_a
        self.b = self.b - self.lr * d_b
        return self.a, self.b


def test1():
    path = 'boston_housing_data.csv'
    data = pd.read_csv(path, skiprows=1, names=['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12','13','value'])
    x = data[['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12','13']]
    y = data[['value']]
    x = x.values  # 452*13
    y = y.values # 452*1
    # print(x.shape)
    pca = PCA(n_components=2)
    new = pca.fit_transform(mat(x[0:400,:]))
    new2 = pca.fit_transform(mat(x[400:452,:]))
    regr_my = LinerRegression()
    # print(type(x[0:400,:]))
    # print(type(mat(x[0:400,:])))
    regr_my.fit(new, mat(y[0:400,:]))
    pre_my = regr_my.predict(new2)

    # 调用库函数
    regr = linear_model.LinearRegression()
    regr.fit(x[0:400,:], y[0:400,:])
    index = np.arange(52)
    pre = regr.predict(x[400:452,:])
    # print(y[400:452,:].shape)   (52,1)
    plt.scatter(index, y[400:452,:].flatten(), s=10, label="实际数据点")
    plt.plot(index, pre, c='r', label="库函数拟合数据")
    plt.plot(index, pre_my, c='g', label="非库函数拟合数据")
    plt.xlabel("样本")
    plt.ylabel("MEDV")
    plt.grid()
    plt.legend()
    plt.show()


def test2():
    # 设置随机生成算法的初始值
    data_size = 100
    #  生出size个符合均分布的浮点数，取值范围为[low, high)，默认取值范围为[0, 1.0)
    x = np.random.uniform(low=1.0, high=10.0, size=data_size)
    y = x * 20 + 10 + np.random.normal(loc=0.0, scale=10.0, size=data_size)
    # 返回一个随机排列
    # shuffled_index = np.random.random(data_size)
    # x = x[shuffled_index]
    # y = y[shuffled_index]
    split_index = int(data_size * 0.75)
    x_train = x[:split_index]
    y_train = y[:split_index]
    x_test = x[split_index:]
    y_test = y[split_index:]
    regr = LinerRegression2(learning_rate=0.01, max_iter=100)
    regr.fit(x_train, y_train)
    pre_my = regr.predict(x_test)
    r1 = sqrt_R(pre_my, y_test)
    # 调用库函数
    regr1 = linear_model.LinearRegression()
    # print(type(x_train))
    regr1.fit(x_train.reshape(-1, 1), y_train.reshape(-1,1))
    a, b = regr1.coef_, regr1.intercept_
    index = np.arange(25)
    pre = regr1.predict(x_test.reshape(-1,1))
    # print(y[400:452,:].shape)   (52,1)
    r2 = sqrt_R(pre, y_test)
    print("非调用库函数的R：",r1)
    print("调用库函数的R：", r2)
    plt.scatter(x_test, y_test, s=10, label="实际数据点")
    plt.plot(x_test, pre, c='r', label="库函数拟合数据")
    plt.plot(x_test, pre_my, c='g', label="非库函数拟合数据")
    plt.xlabel("样本")
    plt.ylabel("MEDV")
    plt.grid()
    plt.legend()
    plt.show()


def sqrt_R(y_pred, y_test):
    y_c = y_pred - y_test
    rss = np.mean(y_c ** 2)
    y_t = y_test - np.mean(y_test)
    tss = np.mean(y_t ** 2)
    return (1 - rss / tss)


if __name__ == '__main__':
    test2()

