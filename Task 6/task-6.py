import numpy as np
import cv2
import matplotlib.pyplot as plt

def showpic(image, title, cmap='gray'):
    plt.figure()
    plt.imshow(image, cmap=cmap)
    plt.title(title)
    plt.axis('off')
    plt.show()

def haar_1level(img):
    rows, cols = img.shape
    r2, c2 = rows // 2, cols // 2
    a = (img[0::2, 0::2] + img[0::2, 1::2]) / np.sqrt(2)
    b = (img[0::2, 0::2] - img[0::2, 1::2]) / np.sqrt(2)
    c = (img[1::2, 0::2] + img[1::2, 1::2]) / np.sqrt(2)
    d = (img[1::2, 0::2] - img[1::2, 1::2]) / np.sqrt(2)
    ll = (a + c) / np.sqrt(2)
    lh = (a - c) / np.sqrt(2)
    hl = (b + d) / np.sqrt(2)
    hh = (b - d) / np.sqrt(2)
    out = np.zeros((rows, cols), dtype=np.float64)
    out[:r2, :c2] = ll
    out[r2:, :c2] = lh
    out[:r2, c2:] = hl
    out[r2:, c2:] = hh
    return out

def inverse_haar_1level(coef):
    rows, cols = coef.shape
    r2, c2 = rows // 2, cols // 2
    ll = coef[:r2, :c2]
    lh = coef[r2:, :c2]
    hl = coef[:r2, c2:]
    hh = coef[r2:, c2:]
    a = (ll + lh) / np.sqrt(2)
    c = (ll - lh) / np.sqrt(2)
    b = (hl + hh) / np.sqrt(2)
    d = (hl - hh) / np.sqrt(2)
    out = np.zeros((rows, cols), dtype=np.float64)
    out[0::2, 0::2] = (a + b) / np.sqrt(2)
    out[0::2, 1::2] = (a - b) / np.sqrt(2)
    out[1::2, 0::2] = (c + d) / np.sqrt(2)
    out[1::2, 1::2] = (c - d) / np.sqrt(2)
    return out

image = None
for path in ['content/Flower.png', 'content/Flower.PNG', 'content/flower.png',
             'content/Flower.jpg', 'content/flower.jpg']:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is not None:
        print(f"Загружено: {path}")
        break
if image is None:
    raise FileNotFoundError("content/Flower.png (или .PNG/.jpg) не найден")

if image.shape != (512, 512):
    print(f"Исходный размер {image.shape}, масштабирую к 512x512")
    image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)

print(f"Размер: {image.shape}, dtype={image.dtype}, min={image.min()}, max={image.max()}")
showpic(image, 'Оригинал (512x512)')

coeff = image.astype(np.float64)
total_pixels = image.size

for level in range(1, 4):
    size = 512 // (2 ** (level - 1))
    coeff[:size, :size] = haar_1level(coeff[:size, :size])

    half = size // 2
    ll = coeff[:half, :half]
    lh = coeff[half:size, :half]
    hl = coeff[:half, half:size]
    hh = coeff[half:size, half:size]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(np.log1p(np.abs(ll)), cmap='gray'); axes[0].set_title(f'LL {half}x{half}')
    axes[1].imshow(np.log1p(np.abs(lh)), cmap='gray'); axes[1].set_title(f'LH {half}x{half}')
    axes[2].imshow(np.log1p(np.abs(hl)), cmap='gray'); axes[2].set_title(f'HL {half}x{half}')
    axes[3].imshow(np.log1p(np.abs(hh)), cmap='gray'); axes[3].set_title(f'HH {half}x{half}')
    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.show()

    compressed = np.zeros_like(coeff)
    compressed[:half, :half] = coeff[:half, :half]
    kept = half * half
    ratio = kept / total_pixels * 100

    print(f"\nУровень {level}: LL = {half}x{half}, оставлено {kept}/{total_pixels} ({ratio:.2f}%)")

    for step in range(level, 0, -1):
        s = 512 // (2 ** (step - 1))
        compressed[:s, :s] = inverse_haar_1level(compressed[:s, :s])

    restored = np.clip(np.rint(compressed), 0, 255).astype(np.uint8)
    mse = np.mean((image.astype(np.float64) - compressed) ** 2)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')
    print(f"  MSE = {mse:.2f}, PSNR = {psnr:.2f} dB")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image, cmap='gray', vmin=0, vmax=255); axes[0].set_title('Оригинал')
    axes[1].imshow(np.log1p(np.abs(coeff)), cmap='gray'); axes[1].set_title(f'Коэффициенты (уровень {level})')
    axes[2].imshow(restored, cmap='gray', vmin=0, vmax=255); axes[2].set_title(f'Восстановлено ({ratio:.2f}%, PSNR={psnr:.1f} dB)')
    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.show()

recon = coeff.copy()
for step in range(3, 0, -1):
    s = 512 // (2 ** (step - 1))
    recon[:s, :s] = inverse_haar_1level(recon[:s, :s])

max_err = np.max(np.abs(image.astype(np.float64) - recon))
print(f"\nПолное восстановление (все коэффициенты): max error = {max_err:.10f}")