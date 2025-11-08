import numpy as np
import matplotlib.pyplot as plt
import warnings
from geopy.distance import great_circle
import pandas as pd
import folium

warnings.filterwarnings('ignore')   # 忽略警告
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 计算两向量间的欧氏距离
def distance(va, vb):
    return np.sqrt(np.sum(np.power(va-vb, 2)))

def dist(va, vb):
    return great_circle(va, vb).meters


# 随机生成质心集合
def center(dataset, k):
    n = dataset.shape[1]  # 特征个数
    cent = np.mat(np.zeros((k, n)))  # 类型所属矩阵
    for i in range(n):
        mini = min(dataset[:, i])
        ran = float(max(dataset[:, i]) - mini)   # 极差
        cent[:, i] = mini + ran * np.random.rand(k, 1)  # 返回k×1数组, 按列初始化质心
    return cent

SSE = []
# kmeans算法
def kmeans(dataset, k):
    num = 0  # 记录迭代次数
    m = dataset.shape[0]  # 数据个数
    cluster = np.mat(np.zeros((m, 2)))  # 每组数据分配情况，第二列记录误差
    initial = center(dataset, k)  # 初始化质心
    flag = True
    while flag:
        flag = False
        num = num +1
        # 1.遍历所有点，更新所属簇
        for i in range(m):
            mindist = np.inf
            minindex = -1
            for j in range(k):
                curdist = distance(dataset[i, :], initial[j, :])
                SSE.append(curdist)
                if curdist < mindist:
                    minindex = j
                    mindist = curdist
            if minindex != cluster[i, 0]:
                flag = True
            cluster[i, 0] = minindex
            cluster[i, 1] = mindist
        # 2.更新质心
        for count in range(k):
            pstcluster = dataset[np.nonzero(cluster[:, 0].A == count)[0]]
            initial[count, :] = np.mean(pstcluster, axis=0)
    return initial, cluster, num


if __name__ == '__main__':
    # 测试
    # va = [45.486502, -122.788346]
    # vb = [45.493150, -122.781021]
    # print(dist(va, vb))
    color = ['purple', 'blue', 'orange', 'green','red']
    path = r"D:\作业\大三\机器学习\poi.csv"
    data = pd.read_csv(path, names=['1', '2'])
    data = data.values
    center, cluster, n = kmeans(data, 5)
    # c = cluster[:, 0]
    bj_map = folium.Map(location=[45,-122], zoom_start=12)
    for i in range(69):
        folium.Marker(
            location=data[i],
            popup='Timberline Lodge',
            icon=folium.Icon(color=color[int(cluster[i,0])])
        ).add_to(bj_map)
        # print(cluster[i,0])
        # print(color[int(cluster[i,0])])
    bj_map.save('map2.html')
    print("完成")
    # print(cluster)

