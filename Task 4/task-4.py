import numpy as np
import cv2
import matplotlib.pyplot as plt

def showpic(image, title, cmap='gray'):
    plt.figure()
    plt.imshow(image, cmap=cmap)
    plt.title(title)
    plt.axis('off')
    plt.show()

def homo_average(img, mask, point, T):
    masked = img[mask > 0]
    if masked.size == 0:
        return False
    return abs(masked.mean() - img[point]) <= T

def homo_std_dev(img, mask, point, T):
    masked = img[mask > 0]
    T_min = 15.0
    if masked.size < 5:
        return abs(masked.mean() - img[point]) <= T_min
    avg = masked.mean()
    std = max(masked.std(), 1.0)
    return abs(avg - img[point]) <= max(T * std, T_min)

def homo_neighbor(img, mask, point, T):
    i, j = point
    h, w = img.shape
    neighbors = []
    if i > 0     and mask[i-1, j] > 0: neighbors.append(img[i-1, j])
    if i < h - 1 and mask[i+1, j] > 0: neighbors.append(img[i+1, j])
    if j > 0     and mask[i, j-1] > 0: neighbors.append(img[i, j-1])
    if j < w - 1 and mask[i, j+1] > 0: neighbors.append(img[i, j+1])
    if not neighbors:
        return False
    return any(abs(int(img[i, j]) - int(nb)) <= T for nb in neighbors)

def region_growing(image, seed_point, homo_fun, r, T):
    mask = np.zeros(image.shape, np.uint8)
    mask[seed_point] = 1
    count = 1
    iterations = 0
    while count > 0 and iterations < 10000:
        count = 0
        local_mask = np.zeros(image.shape, np.uint8)
        for i in range(r, image.shape[0] - r):
            for j in range(r, image.shape[1] - r):
                if mask[i, j] == 0 and mask[i-r:i+r, j-r:j+r].sum() > 0:
                    if homo_fun(image, mask, (i, j), T):
                        local_mask[i, j] = 1
        count = np.count_nonzero(local_mask)
        mask += local_mask
        iterations += 1
    return mask * 255

image = cv2.imread('content/sar_1.jpg')
if image is None:
    raise FileNotFoundError("content/sar_1.jpg не найден")
image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
print(f"Размер: {image_gray.shape}, mean={image_gray.mean():.2f}, std={image_gray.std():.2f}")
showpic(image_gray, 'Оригинал sar_1.jpg')

seed_a = (250, 250); T_a = 10
seed_b = (160, 132); T_b = 20
seed_c = (250, 250); T_c = 30

mask_a = region_growing(image_gray, seed_a, homo_average, 1, T_a)
mask_b = region_growing(image_gray, seed_b, homo_average, 1, T_b)
mask_c = region_growing(image_gray, seed_c, homo_average, 2, T_c)

print(f"A: seed={seed_a}, T={T_a}, r=1 -> {np.count_nonzero(mask_a)} px")
print(f"B: seed={seed_b}, T={T_b}, r=1 -> {np.count_nonzero(mask_b)} px")
print(f"C: seed={seed_c}, T={T_c}, r=2 -> {np.count_nonzero(mask_c)} px")

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
axes[0].imshow(image_gray, cmap='gray')
axes[0].plot(seed_b[1], seed_b[0], 'r*', markersize=15, label=f'seed B {seed_b}')
axes[0].plot(seed_a[1], seed_a[0], 'y*', markersize=15, label=f'seed A/C {seed_a}')
axes[0].set_title('Оригинал + seed')
axes[0].legend()
axes[0].axis('off')

axes[1].imshow(mask_a, cmap='gray')
axes[1].set_title(f'A: T={T_a}, r=1 ({np.count_nonzero(mask_a)} px)')
axes[1].axis('off')

axes[2].imshow(mask_b, cmap='gray')
axes[2].set_title(f'B: T={T_b}, r=1 ({np.count_nonzero(mask_b)} px)')
axes[2].axis('off')

axes[3].imshow(mask_c, cmap='gray')
axes[3].set_title(f'C: T={T_c}, r=2 ({np.count_nonzero(mask_c)} px)')
axes[3].axis('off')

plt.tight_layout()
plt.show()

seed = (160, 132)
T_avg = 20
T_std = 1.5
T_nb = 6

mask_avg = region_growing(image_gray, seed, homo_average, 1, T_avg)
mask_std = region_growing(image_gray, seed, homo_std_dev, 1, T_std)
mask_nb  = region_growing(image_gray, seed, homo_neighbor, 1, T_nb)

print(f"\nhomo_average (T={T_avg}): {np.count_nonzero(mask_avg)} px")
print(f"homo_std_dev (T={T_std}): {np.count_nonzero(mask_std)} px")
print(f"homo_neighbor (T={T_nb}): {np.count_nonzero(mask_nb)} px")

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes[0, 0].imshow(image_gray, cmap='gray')
axes[0, 0].plot(seed[1], seed[0], 'r*', markersize=15)
axes[0, 0].set_title('Оригинал + seed')
axes[0, 0].axis('off')

axes[0, 1].imshow(mask_avg, cmap='gray')
axes[0, 1].set_title(f'homo_average (T={T_avg})\n{np.count_nonzero(mask_avg)} px')
axes[0, 1].axis('off')

axes[1, 0].imshow(mask_std, cmap='gray')
axes[1, 0].set_title(f'homo_std_dev (T={T_std})\n{np.count_nonzero(mask_std)} px')
axes[1, 0].axis('off')

axes[1, 1].imshow(mask_nb, cmap='gray')
axes[1, 1].set_title(f'homo_neighbor (T={T_nb})\n{np.count_nonzero(mask_nb)} px')
axes[1, 1].axis('off')

plt.tight_layout()
plt.show()

palms = cv2.imread('content/palm_1.JPG')
if palms is None:
    palms = cv2.imread('content/palm_1.jpg')
if palms is None:
    raise FileNotFoundError("content/palm_1.JPG (или .jpg) не найден")
palms_gray = cv2.cvtColor(palms, cv2.COLOR_BGR2GRAY)
print(f"\nПальмы: размер {palms_gray.shape}")

showpic(palms_gray, 'Пальмы (gray)')

ret, thresh = cv2.threshold(palms_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
showpic(thresh, f'Otsu (ret={ret:.0f})')

kernel = np.ones((3, 3), np.uint8)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
showpic(opening, 'После morphological opening')

sure_bg = cv2.dilate(opening, kernel, iterations=3)
showpic(sure_bg, 'sure_bg (дилатация)')

opening_blur = cv2.GaussianBlur(opening, (15, 15), 0)
dist = cv2.distanceTransform(opening_blur, cv2.DIST_L2, 5)
showpic(dist, 'Distance Transform')

FG_RATIO = 0.15
_, sure_fg = cv2.threshold(dist, FG_RATIO * dist.max(), 255, 0)
sure_fg = np.uint8(sure_fg)
showpic(sure_fg, f'sure_fg (dist > {FG_RATIO}·max)')

n, lbl, stats, _ = cv2.connectedComponentsWithStats(sure_fg, connectivity=8)
clean = np.zeros_like(sure_fg)
for i in range(1, n):
    if stats[i, cv2.CC_STAT_AREA] > 150:
        clean[lbl == i] = 255
sure_fg = clean
showpic(sure_fg, 'sure_fg после фильтрации (area>150)')

unknown = cv2.subtract(sure_bg, sure_fg)
showpic(unknown, 'unknown = sure_bg - sure_fg')

_, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1
markers[unknown == 255] = 0
showpic(markers.astype(np.uint8), 'Markers перед watershed')

markers = cv2.watershed(palms, markers)

labels = [l for l in np.unique(markers) if l not in (-1, 0, 1)]
num_trees = len(labels)
print(f'Найдено пальмовых деревьев: {num_trees}')

palms_vis = palms.copy()
palms_vis[markers == -1] = [0, 0, 255]
showpic(cv2.cvtColor(palms_vis, cv2.COLOR_BGR2RGB), f'Watershed: {num_trees} деревьев')

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
axes[0].imshow(palms_gray, cmap='gray'); axes[0].set_title('Оригинал'); axes[0].axis('off')
axes[1].imshow(thresh, cmap='gray'); axes[1].set_title('Otsu'); axes[1].axis('off')
axes[2].imshow(sure_fg, cmap='gray'); axes[2].set_title('Центры (sure_fg)'); axes[2].axis('off')
axes[3].imshow(cv2.cvtColor(palms_vis, cv2.COLOR_BGR2RGB)); axes[3].set_title(f'Watershed: {num_trees}'); axes[3].axis('off')
plt.tight_layout()
plt.show()