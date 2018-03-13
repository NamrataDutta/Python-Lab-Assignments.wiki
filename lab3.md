# Question-1
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
database=load_breast_cancer() #Inbuilt databases
classification=database.data
arrange=database.target
slen, swidth, plen, pwidth=train_test_split(classification, arrange, test_size=0.2, random_state=24)
linear=LinearDiscriminantAnalysis() # linear discriminant analysis
logistic=LogisticRegression() # logistic regression
#linear.fit(slen,plen)
#prediction=linear.predict(swidth)
logistic.fit(slen, plen)
prediction=logistic.predict(swidth)
print("The accuracy score for linear regression model is ", accuracy_score(prediction, pwidth)) #accuracy for linear
### Linear Regression
![](https://github.com/NamrataDutta/Python-Lab-Assignments/blob/master/1.JPG)
### Logistic Regression
![](https://github.com/NamrataDutta/Python-Lab-Assignments/blob/master/1A.JPG)
# Question-2
#Import
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn import datasets
data=datasets.load_iris() #Import datasets
classification=data.data
arrange=data.target
slen, swidth, plen, pwidth=train_test_split(classification, arrange, test_size=0.2, random_state=21)
slen1, swidth1, plen1, pwidth1=train_test_split(classification, arrange, test_size=0.2, random_state=22)
vector=SVC(kernel='linear') #linear kernel
vector1=SVC(kernel='rbf') #rbf kernel
vector.fit(slen, plen)
prediction=vector.predict(swidth)
print("The accuracy score for linear kernel", accuracy_score(prediction, pwidth)) #SVC to linear kernel
print(prediction)
vector1.fit(slen1, plen1)
pred=vector.predict(swidth1)
print("The accuracy score RBF kernel", accuracy_score(pred, pwidth1)) #SVC to linear kernel
print(pred)
![](https://github.com/NamrataDutta/Python-Lab-Assignments/blob/master/2.JPG)
# Question-3
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk import ngrams
file = open('word.txt', 'r') #file contents
details = file.read();
lexographic=nltk.WordNetLemmatizer()
characters=word_tokenize(details)
sentences=sent_tokenize(details)
print(sentences)
list1=[]
for line in characters:
    lwords=lexographic.lemmatize(line)
    list1.append(lwords)
print(list1)
print("Bigrams")
sample=[]
bigrams=ngrams(characters, 2) #Bigram operation performed by using ngrams function
for a in bigrams:
    sample.append(a)
print(sample)
frequencydistribution=nltk.FreqDist(sample)
freq=frequencydistribution.most_common()
top5=frequencydistribution.most_common(5)
print("Word frequency of bigrams")
print(freq)
print("Top 5 bigrams")
print(top5)
concatenatesentence=[]
for sentence in sentences:
    for x,y in sample:
        for((word1,word2),count) in top5:
            if(x,y == word1,word2):
                concatenatesentence.append(sentences)
print("Combined sentence")
print(max(concatenatesentence))
![](https://github.com/NamrataDutta/Python-Lab-Assignments/blob/master/3.jpg)
# Question 4
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn import neighbors,datasets
database =datasets.load_iris()
test=database.data
arrange=database.target
slen, swidth, plen, pwidth=train_test_split(test, arrange, test_size=0.2, random_state=22)
knn=neighbors.KNeighborsClassifier(n_neighbors=50)
knn.fit(slen, plen)
prediction=knn.predict(swidth)
print("The accuracy score :", accuracy_score(prediction, pwidth))
![](https://github.com/NamrataDutta/Python-Lab-Assignments/blob/master/4a.JPG)