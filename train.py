import bentoml

from sklearn import svm
from sklearn import datasets

## Load training data
iris=datasets.load_iris()
X,y=iris.data, iris.target

## Train Model 
clf=svm.SVC(gamma='scale')
clf.fit(X,y)

## Save model to the BentoML Local Model Store
saved_model=bentoml.sklearn.save_model("iris_clf",clf)
print(f"Model Saved : {saved_model}")


## iris_clf:qyw5rauaa6zzrdch