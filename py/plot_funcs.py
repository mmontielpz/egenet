import pathmagic

import numpy as np
import matplotlib.pyplot as plt

from modules.utils import get_path

assert pathmagic

# Getting the results path
res_path = get_path('results')
fig_name = res_path + "tanh.svg"

# Define the range of x values
x = np.linspace(-10, 10, 100)

# Calculate the y values for each activation function
y_tanh = np.tanh(x)
y_sigmoid = 1 / (1 + np.exp(-x))
y_relu = np.maximum(0, x)

# Plotting the tanh activation function
plt.figure(figsize=(8, 6))
plt.plot(x, y_tanh, label='tanh')
plt.xlabel('x')
plt.ylabel('f(x)')
# plt.title('Tanh Activation Function')
plt.legend()
plt.grid(True)
plt.savefig(fig_name, format='svg', dpi=300)
# plt.savefig('tanh_activation.png')

plt.figure().clear()
plt.close()
plt.cla()
plt.clf()

# Plotting the sigmoid activation function
fig_name = res_path + "sigmoid.svg"

plt.figure(figsize=(8, 6))
plt.plot(x, y_sigmoid, label='sigmoid')
plt.xlabel('x')
plt.ylabel('f(x)')
# plt.title('Sigmoid Activation Function')
plt.legend()
plt.grid(True)
plt.savefig(fig_name, format='svg', dpi=300)

plt.figure().clear()
plt.close()
plt.cla()
plt.clf()

# Plotting the ReLU activation function
fig_name = res_path + "relu.svg"

plt.figure(figsize=(8, 6))
plt.plot(x, y_relu, label='ReLU')
plt.xlabel('x')
plt.ylabel('f(x)')
# plt.title('ReLU Activation Function')
plt.legend()
plt.grid(True)
plt.savefig(fig_name, format='svg', dpi=300)

plt.figure().clear()
plt.close()
plt.cla()
plt.clf()
