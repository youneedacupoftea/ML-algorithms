from sklearn import datasets
from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn import tree
import pydotplus
from IPython.display import display, Image
import numpy as np

iris = datasets.load_iris()
x_data = iris.data
y_data = iris.target
# np.random.seed(116)  # 使用相同的seed，保证输入特征和标签一一对应
# np.random.shuffle(x_data)
# np.random.seed(116)
# np.random.shuffle(y_data)
# # 训练集为前120行，测试集为后30行
# x_train = x_data[:-30]
# y_train = y_data[:-30]
# x_test = x_data[-30:]
# y_test = y_data[-30:]
x_train, x_test, y_train, y_test = train_test_split(x_data,y_data,test_size=0.3,random_state=0)


# 高斯朴素贝叶斯
def test1():
    clf = GaussianNB()
    clf = clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)
    print("高斯朴素贝叶斯，测试样本总数： %d 分类错误样本数 : %d" % (x_test.shape[0], (y_test != y_pred).sum()))
    print('acc:',clf.score(x_test,y_test))


# 多项式分布朴素贝叶斯
def test1_02():
    clf = MultinomialNB()
    clf = clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)
    print("多项式朴素贝叶斯，测试样本总数： %d 分类错误样本数 : %d" % (x_test.shape[0], (y_test != y_pred).sum()))
    print('acc:', clf.score(x_test, y_test))

# 决策树
def test2():
    clf = tree.DecisionTreeClassifier(criterion='entropy')
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)
    # print(clf.score(x_test,y_test))
    print("决策树，测试样本总数： %d 分类错误样本数 : %d" % (x_test.shape[0], (y_test != y_pred).sum()))
    print('acc:', clf.score(x_test, y_test))
    # dot_data = tree.export_graphviz(clf, out_file=None,feature_names=iris.feature_names,
    #                                 class_names=iris.target_names,filled=True,rounded=True,special_characters=True)
    # graph = pydotplus.graph_from_dot_data(dot_data)
    # graph.write_png('iris.png')
    # display(Image(graph.create_png()))


def test3():
    clf = RandomForestClassifier()
    clf = clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)
    print("随机森林，测试样本总数： %d 分类错误样本数 : %d" % (x_test.shape[0], (y_test != y_pred).sum()))
    print('acc:', clf.score(x_test, y_test))


if __name__ == '__main__':
    test1()
    test1_02()
    test2()
    test3()