import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity, mean_squared_error

image = cv2.imread('content/sar_1_gray.jpg', cv2.IMREAD_GRAYSCALE)
if image is None:
    raise FileNotFoundError("content/sar_1_gray.jpg не найден")

print(f"[INFO] shape={image.shape}, min={image.min()}, "
      f"max={image.max()}, mean={image.mean():.2f}, std={image.std():.2f}")

plt.figure(figsize=(6, 6))
plt.imshow(image, cmap='gray')
plt.title('Оригинал sar_1_gray.jpg')
plt.axis('off')
plt.show()

hist = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel()
hist_cum = hist.cumsum()
hist_norm = hist / image.size

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].plot(hist);      axes[0].set_title('Обычная гистограмма')
axes[1].plot(hist_cum);  axes[1].set_title('Кумулятивная')
axes[2].plot(hist_norm); axes[2].set_title('Нормированная')
for ax in axes:
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

def gamma_correction_lut(img, gamma):
    table = np.array(
        [((i / 255.0) ** gamma) * 255 for i in range(256)]
    ).astype(np.uint8)
    return cv2.LUT(img, table)

gamma_low = 0.5
gamma_high = 2.0

image_gamma_low = gamma_correction_lut(image, gamma_low)
image_gamma_high = gamma_correction_lut(image, gamma_high)

print(f"\n[GAMMA] γ={gamma_low}: mean={image_gamma_low.mean():.2f} (было {image.mean():.2f})")
print(f"[GAMMA] γ={gamma_high}: mean={image_gamma_high.mean():.2f} (было {image.mean():.2f})")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
axes[0].imshow(image, cmap='gray');            axes[0].set_title('Оригинал')
axes[1].imshow(image_gamma_low, cmap='gray');  axes[1].set_title(f'γ={gamma_low} (осветление)')
axes[2].imshow(image_gamma_high, cmap='gray'); axes[2].set_title(f'γ={gamma_high} (затемнение)')
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.show()

def compare(orig, corr, label):
    mse = mean_squared_error(orig, corr)
    (ssim, diff) = structural_similarity(orig, corr, full=True, data_range=255)
    diff = (diff * 255).astype(np.uint8)
    print(f"[COMPARE] {label}: MSE = {mse:.2f}, SSIM = {ssim:.4f}")
    return mse, ssim, diff

mse_low,  ssim_low,  diff_low  = compare(image, image_gamma_low,  f'γ={gamma_low}')
mse_high, ssim_high, diff_high = compare(image, image_gamma_high, f'γ={gamma_high}')

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].imshow(diff_low);  axes[0].set_title(f'Карта различий, γ={gamma_low}')
axes[1].imshow(diff_high); axes[1].set_title(f'Карта различий, γ={gamma_high}')
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.show()

image_2 = cv2.imread('content/sar_2_color.jpg')
if image_2 is not None:
    image_gray_2 = cv2.cvtColor(image_2, cv2.COLOR_BGR2GRAY)
    eq_gray = cv2.equalizeHist(image_gray_2)
    src = 'content/sar_2_color.jpg'
else:
    eq_gray = cv2.equalizeHist(image)
    src = 'sar_1_gray.jpg (fallback)'

E_ref, D_ref = eq_gray.mean(), eq_gray.std()
E_src, D_src = image.mean(),   image.std()

print(f"\n[STAT] eq_gray ({src}): E={E_ref:.2f}, D={D_ref:.2f}")
print(f"[STAT] source sar_1_gray: E={E_src:.2f}, D={D_src:.2f}")

corrected_stat = E_ref + (image.astype(np.float32) - E_src) * (D_ref / D_src)
corrected_stat = np.clip(corrected_stat, 0, 255).astype(np.uint8)

print(f"[STAT] result: mean={corrected_stat.mean():.2f}, std={corrected_stat.std():.2f}")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
axes[0].imshow(image, cmap='gray');          axes[0].set_title('Исходное sar_1_gray')
axes[1].imshow(eq_gray, cmap='gray');        axes[1].set_title(f'eq_gray ({src})')
axes[2].imshow(corrected_stat, cmap='gray'); axes[2].set_title('Статистическая коррекция')
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.show()

thresholds = [50, 100, 150, 200, 250]

methods = [
    ('BINARY',     cv2.THRESH_BINARY),
    ('BINARY_INV', cv2.THRESH_BINARY_INV),
    ('TRUNC',      cv2.THRESH_TRUNC),
    ('TOZERO',     cv2.THRESH_TOZERO),
    ('TOZERO_INV', cv2.THRESH_TOZERO_INV),
]

for name, method in methods:
    print(f"\n[THRESH] {name}")
    fig, axes = plt.subplots(1, len(thresholds) + 1, figsize=(24, 5))
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Оригинал')
    axes[0].axis('off')

    for ax, t in zip(axes[1:], thresholds):
        _, thresh_img = cv2.threshold(image, t, 255, method)
        uniq = np.unique(thresh_img)
        n0 = int(np.sum(thresh_img == 0))
        n255 = int(np.sum(thresh_img == 255))
        print(f"  t={t:3d}: unique={uniq[:5]}{'...' if len(uniq) > 5 else ''}, "
              f"count(0)={n0}, count(255)={n255}, max={thresh_img.max()}, "
              f"min_nonzero={thresh_img[thresh_img > 0].min() if np.any(thresh_img > 0) else 'N/A'}")

        ax.imshow(thresh_img, cmap='gray')
        ax.set_title(f'{name}, t={t}')
        ax.axis('off')

    plt.tight_layout()
    plt.show()