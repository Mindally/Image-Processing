import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity, mean_squared_error

def add_gaussian_noise(image, mean=0, stddev=100):
    noise = np.zeros(image.shape, np.uint8)
    cv2.randn(noise, mean, stddev)
    return cv2.add(image, noise)

def add_uniform_noise(image, low=0, high=50):
    noise = np.zeros(image.shape, np.uint8)
    cv2.randu(noise, low, high)
    return cv2.add(image, noise)

def evaluate(original, noisy, filters_dict, title):
    print(f"\n=== {title} ===")
    mse0 = mean_squared_error(original, noisy)
    ssim0 = structural_similarity(original, noisy, data_range=255)
    print(f"{'Noisy':<25} | MSE = {mse0:8.2f} | SSIM = {ssim0:.4f}")
    print("-" * 55)
    results = {'Noisy': (mse0, ssim0)}
    for name, img in filters_dict.items():
        mse = mean_squared_error(original, img)
        ssim = structural_similarity(original, img, data_range=255)
        print(f"{name:<25} | MSE = {mse:8.2f} | SSIM = {ssim:.4f}")
        results[name] = (mse, ssim)
    best_mse = min(results, key=lambda k: results[k][0])
    best_ssim = max(results, key=lambda k: results[k][1])
    print(f"\nЛучший по MSE : {best_mse} (MSE={results[best_mse][0]:.2f})")
    print(f"Лучший по SSIM: {best_ssim} (SSIM={results[best_ssim][1]:.4f})")
    return results

def plot_grid(images, titles, ncols=4):
    n = len(images)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))
    axes = axes.flatten()
    for i, (img, t) in enumerate(zip(images, titles)):
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(t)
        axes[i].axis('off')
    for j in range(n, len(axes)):
        axes[j].axis('off')
    plt.tight_layout()
    plt.show()

image = cv2.imread('content/img.jpg')
if image is None:
    raise FileNotFoundError("content/img.jpg не найден")
image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
print(f"[INFO] shape={image_gray.shape}, mean={image_gray.mean():.2f}, std={image_gray.std():.2f}")

plt.imshow(image_gray, cmap='gray')
plt.title('Оригинал img.jpg')
plt.axis('off')
plt.show()

noisy_gauss = add_gaussian_noise(image_gray, mean=0, stddev=100)
plt.imshow(noisy_gauss, cmap='gray')
plt.title('Шум Гаусса (mean=0, stddev=100)')
plt.axis('off')
plt.show()

filters_gauss = {
    'Median k=5':        cv2.medianBlur(noisy_gauss, 5),
    'Gaussian (5,5)':    cv2.GaussianBlur(noisy_gauss, (5, 5), 0),
    'Bilateral(9,75,75)': cv2.bilateralFilter(noisy_gauss, 9, 75, 75),
    'NLM h=10':          cv2.fastNlMeansDenoising(noisy_gauss, h=10),
    'NLM h=25':          cv2.fastNlMeansDenoising(noisy_gauss, h=25),
    'NLM h=50':          cv2.fastNlMeansDenoising(noisy_gauss, h=50),
}

evaluate(image_gray, noisy_gauss, filters_gauss, 'Шум Гаусса')
plot_grid(
    [image_gray, noisy_gauss] + list(filters_gauss.values()),
    ['Оригинал', 'Шум Гаусса'] + list(filters_gauss.keys())
)

noisy_uniform = add_uniform_noise(image_gray, low=0, high=50)
plt.imshow(noisy_uniform, cmap='gray')
plt.title('Постоянный шум (low=0, high=50)')
plt.axis('off')
plt.show()

filters_uni = {
    'Median k=5':        cv2.medianBlur(noisy_uniform, 5),
    'Gaussian (5,5)':    cv2.GaussianBlur(noisy_uniform, (5, 5), 0),
    'Bilateral(9,75,75)': cv2.bilateralFilter(noisy_uniform, 9, 75, 75),
    'NLM h=10':          cv2.fastNlMeansDenoising(noisy_uniform, h=10),
    'NLM h=25':          cv2.fastNlMeansDenoising(noisy_uniform, h=25),
    'NLM h=50':          cv2.fastNlMeansDenoising(noisy_uniform, h=50),
}

evaluate(image_gray, noisy_uniform, filters_uni, 'Постоянный шум')
plot_grid(
    [image_gray, noisy_uniform] + list(filters_uni.values()),
    ['Оригинал', 'Постоянный шум'] + list(filters_uni.keys())
)