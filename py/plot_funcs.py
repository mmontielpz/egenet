import pathmagic
import numpy as np
import matplotlib.pyplot as plt

from modules.utils import get_path

assert pathmagic

# Getting the results path
res_path = get_path('results')
fig_name = res_path + "tanh.svg"

font_size = 24
fig_size_w = 12
fig_size_h = 10
label_size = 20

# Define the range of x values
x = np.linspace(-10, 10, 100)

# Calculate the y values for each activation function
y_tanh = np.tanh(x)
y_sigmoid = 1 / (1 + np.exp(-x))
y_relu = np.maximum(0, x)

# Plotting the tanh activation function
plt.figure(figsize=(fig_size_w, fig_size_h))
plt.plot(x, y_tanh)
plt.xlabel('x', fontsize=font_size)
plt.ylabel('f(x)', fontsize=font_size)
# plt.legend()

plt.tick_params(axis='both', which='major', labelsize=label_size, size=12)

plt.grid(True)
plt.savefig(fig_name, format='svg', dpi=300)

plt.figure().clear()
plt.close()
plt.cla()
plt.clf()

# Plotting the sigmoid activation function
fig_name = res_path + "sigmoid.svg"

plt.figure(figsize=(fig_size_w, fig_size_h))
plt.plot(x, y_sigmoid)
plt.xlabel('x', fontsize=font_size)
plt.ylabel('f(x)', fontsize=font_size)
# plt.legend()

# Increase the size of ticks
plt.tick_params(axis='both', which='major', labelsize=label_size, size=12)

plt.grid(True)
plt.savefig(fig_name, format='svg', dpi=300)

plt.figure().clear()
plt.close()
plt.cla()
plt.clf()

# Plotting the ReLU activation function
fig_name = res_path + "relu.svg"

plt.figure(figsize=(fig_size_w, fig_size_h))
plt.plot(x, y_relu)
plt.xlabel('x', fontsize=font_size)
plt.ylabel('f(x)', fontsize=font_size)
# plt.legend()

plt.tick_params(axis='both', which='major', labelsize=label_size, size=12)

plt.grid(True)
plt.savefig(fig_name, format='svg', dpi=300)

plt.figure().clear()
plt.close()
plt.cla()
plt.clf()
