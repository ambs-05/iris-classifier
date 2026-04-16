import joblib
from sklearn.metrics import confusion_matrix
import os
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
import os

iris = load_iris()
X = iris.data
y = iris.target
print(iris.feature_names, iris.target_names)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print('predictions:', y_pred[:5])
print('True labels:', y_test[:5])
accuracy= accuracy_score(y_test, y_pred)
print('accuracy:', accuracy)

model2 = KNeighborsClassifier(n_neighbors=5)
model2.fit(X_train, y_train)
y_pred2 = model2.predict(X_test)
print('k_NN accuracy:', accuracy_score(y_test, y_pred2))

y_true = y_test
IC = type('IdentityClassifier', (), {'predict': lambda i : i, '_estimator_type': 'classifier'})
cm = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, values_format=' .2%')
cm.figure_.savefig('confusion_matrix.png')

def save_confusion_matrix(y_true, y_pred, save_path, filename='confusion_matrix.png', target=None):
   
    os.makedirs(save_path, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted0', 'Predicted 1', 'Predicted 2'],
                yticklabels=['Actual0', 'Actual 1', 'Actual 2'])  
    
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    full_path = os.path.join(save_path, filename)
    plt.savefig(full_path)
    plt.close()
    print(f'Confusion matrix saved to {full_path}')  
    
save_confusion_matrix(y_true, y_pred, 'outputs', 'confusion_matrix_model1.png', target=iris.target_names)

save_path= 'outputs'
filename= 'model'
folder_path=os.path.join(save_path)
print (folder_path)
joblib.dump(model, os.path.join(folder_path, filename + '.joblib'))
git add README.md
