import matplotlib.pyplot as plt


def plot_sample(img, ax=None):
    if not ax:
        fig, ax = plt.subplots(figsize=(10, 6))

    ax.imshow(img)

    plt.show()
