#file1
from tensorflow import keras
import numpy as np
from matplotlib import pyplot as plt
# load dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
print('x_train is {}'.format(x_train.shape))
print('y_train is {}'.format(y_train.shape))
print('x_test  is {}'.format(x_test.shape))
print('y_test  is {}'.format(y_test.shape))
y_train[:5]
# show some samples of the dataset
plt.figure(figsize=(25,4))
for i in range(8):
    plt.subplot(1,8,i+1)
    plt.imshow(x_train[i], cmap='gray')
    plt.xticks([])
    plt.yticks([])
    plt.title(y_train[i])
h = np.zeros(10)
for n in range(y_train.shape[0]):
  h[y_train[n]] += 1

print(h)
plt.stem(h)

# print(np.bincount(y_train, minlength=10))

# print(np.unique(y_train, return_counts=True))
h = np.zeros(10)
for n in range(y_test.shape[0]):
  h[y_test[n]] += 1

print(h)
plt.ylim(0, 1200)
plt.stem(h)

# print(np.bincount(y_test, minlength=10))
#
# print(np.unique(y_test, return_counts=True))
nums = 10
image = np.ones((30*1, 30*nums))*255
for n in range(nums):
    ind = np.where(y_train == n)
    image[1:29, n*30:(n+1)*30-2] = np.average(x_train[ind], axis=0)

plt.figure(figsize=(10, 10))
plt.imshow(image, 'gray')
plt.xticks([])
plt.yticks([])
plt.axis('off');