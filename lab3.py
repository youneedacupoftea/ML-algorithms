import os
import re
import string
import math

# 数据集读取
def read(pathh, paths):
    filesh = os.listdir(pathh)  # 得到文件夹下的所有文件名称
    filess = os.listdir(paths)
    txts = []
    target = []
    for file in filesh:  # 遍历文件夹
        position = path_h + '\\' + file  # 构造绝对路径，"\\"，其中一个'\'为转义符
        # print(position)
        with open(position, "r", encoding='ISO-8859-1') as f:  # 打开文件
            data = f.read()  # 读取文件
            txts.append(data)
            target.append(0)

    for file in filess:
        position = path_s + '\\' + file
        # print(position)
        with open(position, "r", encoding='ISO-8859-1') as f:
            data = f.read()
            txts.append(data)
            target.append(1)

    return txts, target

# 清除空格，统计单词
def Count(data):
    translator = str.maketrans("", "", string.punctuation)
    text = data.translate(translator).lower()
    text = re.split("\W+", text)
    # 计算某个单词出现的次数
    word_counts = {}
    for word in text:
        word_counts[word] = word_counts.get(word, 0.0) + 1.0

    return word_counts


class NBclassifier():
    def __init__(self):
        self.num_messages = {}
        self.log_class_priors = {}
        self.word_counts = {}
        # 建立一个集合存储所有出现的单词
        self.vocab = set()
        self.word_counts['spam'] = {}
        self.word_counts['ham'] = {}

    def fit(self, X, Y):
        # 统计spam和ham邮件的个数
        self.num_messages['spam'] = sum(1 for label in Y if label == 1)
        self.num_messages['ham'] = sum(1 for label in Y if label == 0)
        # 统计两类占比
        self.log_class_priors['spam'] = math.log(self.num_messages['spam']/(self.num_messages['spam']+self.num_messages['ham']))
        self.log_class_priors['ham'] = math.log(self.num_messages['ham'] / (self.num_messages['spam'] + self.num_messages['ham']))
        # 词汇出现次数
        for x, y in zip(X, Y):
            c = 'spam' if y == 1 else 'ham'
            counts = Count(x)  # 单词：次数
            for word, count in counts.items():
                if word not in self.vocab:
                    self.vocab.add(word)  # 确保self.vocab中含有所有邮件中的单词
                # 某类中各词出现次数
                if word not in self.word_counts[c]:
                    self.word_counts[c][word] = 0.0
                self.word_counts[c][word] += count

    def predict(self, X):
        result = []
        flag_1 = 0
        # 遍历所有的测试集
        for x in X:
            counts = Count(x)
            spam_score = 0
            ham_score = 0
            flag_2 = 0
            for word, _ in counts.items():
                if word not in self.vocab:
                    continue
                # 下面计算P(内容|垃圾邮件)和P(内容|正常邮件),所有的单词都要进行拉普拉斯平滑
                else:
                    # 该单词存在于正常邮件的训练集和垃圾邮件的训练集当中
                    if word in self.word_counts['spam'].keys() and word in self.word_counts['ham'].keys():
                        log_w_given_spam = math.log(
                            (self.word_counts['spam'][word] + 1) / (sum(self.word_counts['spam'].values()) + len(self.vocab)))
                        log_w_given_ham = math.log(
                            (self.word_counts['ham'][word] + 1) / (sum(self.word_counts['ham'].values()) + len(self.vocab)))
                    # 该单词存在于垃圾邮件的训练集当中,但不存在于正常邮件的训练集当中
                    if word in self.word_counts['spam'].keys() and word not in self.word_counts['ham'].keys():
                        log_w_given_spam = math.log(
                            (self.word_counts['spam'][word] + 1) / (sum(self.word_counts['spam'].values()) + len(self.vocab)))
                        log_w_given_ham = math.log(1 / (sum(self.word_counts['ham'].values()) + len(self.vocab)))
                    # 该单词存在于正常邮件的训练集当中,但不存在于垃圾邮件的训练集当中
                    if word not in self.word_counts['spam'].keys() and word in self.word_counts['ham'].keys():
                        log_w_given_spam = math.log(1 / (sum(self.word_counts['spam'].values()) + len(self.vocab)))
                        log_w_given_ham = math.log(
                            (self.word_counts['ham'][word] + 1) / (sum(self.word_counts['ham'].values()) + len(
                                self.vocab)))

                # 把计算到的P(内容|垃圾邮件)和P(内容|正常邮件)加起来
                spam_score += log_w_given_spam
                ham_score += log_w_given_ham

                flag_2 += 1

                # 最后，还要把先验加上去，即P(垃圾邮件)和P(正常邮件)
                spam_score += self.log_class_priors['spam']
                ham_score += self.log_class_priors['ham']

            # 最后进行预测，如果spam_score > ham_score则标志为1，即垃圾邮件
            if spam_score > ham_score:
                result.append(1)
            else:
                result.append(0)

            flag_1 += 1

        return result



if __name__ == '__main__':
    path_h = "D:\作业\大三\机器学习\email\ham"
    path_s = "D:\作业\大三\机器学习\email\spam"
    data, target = read(path_h, path_s)
    path = r"D:\作业\大三\机器学习\email\test"
    file= os.listdir(path)
    test = []
    for file in file:  # 遍历文件夹
        position = path + '\\' + file
        with open(position, "r", encoding='ISO-8859-1') as f:  # 打开文件
            d = f.read()  # 读取文件
            test.append(d)
    classfier = NBclassifier()
    classfier.fit(data,target)
    re = classfier.predict(test)
    print(re)
    # count(data)

