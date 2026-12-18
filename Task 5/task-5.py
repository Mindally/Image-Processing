import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.feature import peak_local_max

def showpic(image, title, cmap='gray'):
    plt.figure()
    plt.imshow(image, cmap=cmap)
    plt.title(title)
    plt.axis('off')
    plt.show()

img = None
for path in ['content/periodic_noise.JPG', 'content/periodic_noise.jpg']:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        break
if img is None:
    raise FileNotFoundError("content/periodic_noise.JPG/.jpg не найден")
print(f"Размер: {img.shape}, min={img.min()}, max={img.max()}, mean={img.mean():.2f}")
showpic(img, 'Original')

def gaussian_kernel_2d(ksize, sigma):
    ax = np.arange(-(ksize // 2), ksize // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return k / k.sum()

def gaussian_highpass_kernel(ksize, sigma):
    g = gaussian_kernel_2d(ksize, sigma)
    delta = np.zeros_like(g)
    delta[ksize // 2, ksize // 2] = 1.0
    return delta - g

ksize = 11
sigma = 2.0
hp_kernel = gaussian_highpass_kernel(ksize, sigma)
print(f"\nHP kernel {ksize}x{ksize}, sigma={sigma}, sum={hp_kernel.sum():.6f}")
showpic(hp_kernel, f'Gaussian HP kernel (spatial, {ksize}x{ksize}, sigma={sigma})', cmap='gray')

hp_spatial = cv2.filter2D(img.astype(np.float32), -1, hp_kernel)
hp_spatial_disp = np.clip(np.abs(hp_spatial), 0, 255).astype(np.uint8)
showpic(hp_spatial_disp, 'HP spatial (filter2D, |result|)')

def gaussian_hp_mask(shape, D0):
    rows, cols = shape
    cy, cx = rows // 2, cols // 2
    u = np.arange(rows) - cy
    v = np.arange(cols) - cx
    u, v = np.meshgrid(u, v, indexing='ij')
    d2 = u**2 + v**2
    return 1.0 - np.exp(-d2 / (2.0 * D0**2))

D0 = 12
mask_hp = gaussian_hp_mask(img.shape, D0).astype(np.float32)
showpic(mask_hp, f'Gaussian HP mask (freq, D0={D0})')

dft_hp_input = cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT)
dft_hp_shift = np.fft.fftshift(dft_hp_input)
mask_2ch = np.dstack([mask_hp, mask_hp])
dft_hp_mul = dft_hp_shift * mask_2ch
img_hp_freq = cv2.idft(np.fft.ifftshift(dft_hp_mul))
img_hp_freq = cv2.magnitude(img_hp_freq[:, :, 0], img_hp_freq[:, :, 1])
img_hp_freq_disp = np.clip(img_hp_freq, 0, 255).astype(np.uint8)
showpic(img_hp_freq_disp, 'HP frequency domain (D0=12)')

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img, cmap='gray'); axes[0].set_title('Original'); axes[0].axis('off')
axes[1].imshow(hp_spatial_disp, cmap='gray'); axes[1].set_title('Spatial HP (delta - G)'); axes[1].axis('off')
axes[2].imshow(img_hp_freq_disp, cmap='gray'); axes[2].set_title('Freq HP (1 - exp)'); axes[2].axis('off')
plt.tight_layout()
plt.show()

def fft_convolve(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    ph, pw = h + kh - 1, w + kw - 1
    padded_img = np.zeros((ph, pw), dtype=np.float64)
    padded_img[:h, :w] = image
    padded_ker = np.zeros((ph, pw), dtype=np.float64)
    padded_ker[:kh, :kw] = kernel
    F_img = np.fft.fft2(padded_img)
    F_ker = np.fft.fft2(padded_ker)
    conv_full = np.real(np.fft.ifft2(F_img * F_ker))
    return conv_full[kh // 2:kh // 2 + h, kw // 2:kw // 2 + w]

low_kernel = gaussian_kernel_2d(11, 2.0)
showpic(low_kernel, 'Gaussian low-pass kernel (spatial)', cmap='viridis')

img_conv_fft = fft_convolve(img.astype(np.float64), low_kernel)
img_conv_fft_disp = np.clip(img_conv_fft, 0, 255).astype(np.uint8)

img_conv_ref = cv2.filter2D(img.astype(np.float32), -1, low_kernel.astype(np.float32))
img_conv_ref_disp = np.clip(img_conv_ref, 0, 255).astype(np.uint8)

diff = np.abs(img_conv_fft - img_conv_ref)
print(f"\nFFT vs filter2D: max diff = {diff.max():.4f}, mean diff = {diff.mean():.6f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img, cmap='gray'); axes[0].set_title('Original'); axes[0].axis('off')
axes[1].imshow(img_conv_fft_disp, cmap='gray'); axes[1].set_title('FFT convolution'); axes[1].axis('off')
axes[2].imshow(img_conv_ref_disp, cmap='gray'); axes[2].set_title('cv2.filter2D (reference)'); axes[2].axis('off')
plt.tight_layout()
plt.show()

dft_noisy = cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift_noisy = np.fft.fftshift(dft_noisy)
magnitude_spectrum = 20 * np.log(cv2.magnitude(dft_shift_noisy[:, :, 0], dft_shift_noisy[:, :, 1]) + 1)
showpic(magnitude_spectrum, 'Noisy spectrum (log)')

rows, cols = img.shape
local_max = peak_local_max(magnitude_spectrum, min_distance=15, threshold_abs=180)
print(f"\nFound peaks: {len(local_max)}")
print("Coords (y, x):", local_max.tolist())

notch_mask = np.ones((rows, cols, 2), dtype=np.uint8)
center_x, center_y = cols // 2, rows // 2

for peak in local_max:
    y, x = peak
    distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    if distance > 35:
        cv2.circle(notch_mask, (x, y), 6, (0, 0), -1)

dft_notch = dft_shift_noisy * notch_mask
filtered_spectrum = 20 * np.log(cv2.magnitude(dft_notch[:, :, 0], dft_notch[:, :, 1]) + 1)
showpic(filtered_spectrum, 'Spectrum after notch (radius=6, dist>35)')

img_idft = cv2.idft(np.fft.ifftshift(dft_notch))
img_clean = cv2.magnitude(img_idft[:, :, 0], img_idft[:, :, 1])
img_clean_disp = np.clip(img_clean, 0, 255).astype(np.uint8)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img, cmap='gray'); axes[0].set_title('Noisy input'); axes[0].axis('off')
axes[1].imshow(filtered_spectrum, cmap='gray'); axes[1].set_title('Notched spectrum'); axes[1].axis('off')
axes[2].imshow(img_clean_disp, cmap='gray'); axes[2].set_title('Denoised'); axes[2].axis('off')
plt.tight_layout()
plt.show()