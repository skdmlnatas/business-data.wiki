```
from tensorflow import keras<
from tensorflow.keras import layers
model = keras.Sequential([
    layers.Dense(512, activation="relu"),
    layers.Dense(10, activation="softmax")
])
```
```
model.compile(optimizer="rmsprop",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
```
* rmsprop: DG의 변형
```
train_images = train_images.reshape((60000, 28 * 28))
train_images = train_images.astype("float32") / 255   #normalization 
test_images = test_images.reshape((10000, 28 * 28))
test_images = test_images.astype("float32") / 255
```
```
model.fit(train_images, train_labels, epochs=5, batch_size=128)
```
* 훈련 데이터와 라벨을 넣고 epochs 수만큼 반복 학습.
* batch_size 만큼 묶어서 학습시킴.
### 한 줄씩 학습하기
```
test_digits = test_images[0:10]
predictions = model.predict(test_digits)
predictions[0]
```
1/1 [==============================] - 0s 63ms/step<br>
array([3.1996086e-07, 2.3340445e-09, 1.8224286e-05, 2.9603852e-05,<br>
       2.8696108e-12, 1.6327094e-07, 4.1771074e-12, 9.9994707e-01,<br>
       1.1734858e-07, 4.5164657e-06], dtype=float32)
```
predictions[0].argmax()
```
인덱스 0의 최대값은 7
```
predictions[0][7]
```
인덱스 0의 인덱스 7 의 확률 값은 0.9999471
```
test_labels[0]
```
그래서 나온 결론은 "그림은 7이다!"]<br>
### 한방에 구하기
```
test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f"테스트 정확도: {test_acc}")
```
313/313 [==============================] - 1s 2ms/step - loss: 0.0754 - accuracy: 0.9777
테스트 정확도: 0.9776999950408936
* 훈련 데이터보다는 조금 떨어지지만, 높은 정확도를 보임.
<br><br>
* 이미지 확인하는 방법
```
import matplotlib.pyplot as plt
digit = train_images[4]
plt.imshow(digit, cmap=plt.cm.binary)
plt.show()
```
## 함수 구현 (단순하게)
* ReLU
```
def naive_relu(x):
    assert len(x.shape) == 2
    x = x.copy()
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            x[i, j] = max(x[i, j], 0)
    return x
```
* 덧셈
```
def naive_add(x, y):
    assert len(x.shape) == 2
    assert x.shape == y.shape
    x = x.copy()
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            x[i, j] += y[i, j]
    return x
```
* dot product
```
def naive_vector_dot(x, y):
    assert len(x.shape) == 1
    assert len(y.shape) == 1
    assert x.shape[0] == y.shape[0]
    z = 0.
    for i in range(x.shape[0]):
        z += x[i] * y[i]
    return z
```
```
def naive_matrix_vector_dot(x, y):
    assert len(x.shape) == 2
    assert len(y.shape) == 1
    assert x.shape[1] == y.shape[0]
    z = np.zeros(x.shape[0])
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            z[i] += x[i, j] * y[j]
    return z
```
```
def naive_matrix_dot(x, y):
    assert len(x.shape) == 2
    assert len(y.shape) == 2
    assert x.shape[1] == y.shape[0]
    z = np.zeros((x.shape[0], y.shape[1]))
    for i in range(x.shape[0]):
        for j in range(y.shape[1]):
            row_x = x[i, :]
            column_y = y[:, j]
            z[i, j] = naive_vector_dot(row_x, column_y)
    return z
```
***

* 확률적 경사 하강법 (Stochastic Gradiant Descent method, SGD): batch 단위로 묶어서 gd를 적용하는 방