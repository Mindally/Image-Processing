import numpy as np
import cv2
import matplotlib.pyplot as plt
import math

image = cv2.imread('content/sar_3.jpg')
if image is None:
    raise FileNotFoundError("content/sar_3.jpg не найден")
image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
print(f"Размер: {image_gray.shape}, mean={image_gray.mean():.2f}, std={image_gray.std():.2f}")

plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('Оригинал sar_3.jpg')
plt.axis('off')
plt.show()

blur = cv2.GaussianBlur(image_gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150, apertureSize=3)
plt.imshow(edges, cmap='gray')
plt.title('Границы Canny (50, 150)')
plt.axis('off')
plt.show()

lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=80, maxLineGap=20)
print(f"Найдено линий: {0 if lines is None else len(lines)}")

result = image.copy()
best_line = None
max_len = 0.0

if lines is not None:
    lines = lines.reshape(-1, 4)
    for x1, y1, x2, y2 in lines:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.line(result, (x1, y1), (x2, y2), (255, 0, 0), 2, cv2.LINE_AA)
        length = math.hypot(x2 - x1, y2 - y1)
        if length > max_len:
            max_len = length
            best_line = (x1, y1, x2, y2)

if best_line is not None:
    x1, y1, x2, y2 = best_line
    cv2.line(result, (x1, y1), (x2, y2), (0, 255, 0), 4, cv2.LINE_AA)
    print(f"Наиболее протяжённый участок: ({x1},{y1}) -> ({x2},{y2})")
    print(f"Длина: {max_len:.2f} px")
else:
    print("Участок не найден")

plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title('Линии Хафа (синие) + самая длинная (зелёная)')
plt.axis('off')
plt.show()

_, bin_50  = cv2.threshold(image_gray, 50,  255, cv2.THRESH_BINARY)
_, bin_100 = cv2.threshold(image_gray, 100, 255, cv2.THRESH_BINARY)
_, bin_150 = cv2.threshold(image_gray, 150, 255, cv2.THRESH_BINARY)
_, bin_otsu = cv2.threshold(image_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
bin_adaptive = cv2.adaptiveThreshold(
    image_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 71, 21)
bin_adaptive_inv = cv2.adaptiveThreshold(
    image_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 71, 30)

binarizations = {
    'Manual T=50':         bin_50,
    'Manual T=100':        bin_100,
    'Manual T=150':        bin_150,
    'Otsu':                bin_otsu,
    'Adaptive (71,21)':    bin_adaptive,
    'Adaptive INV (71,30)': bin_adaptive_inv,
}

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for ax, (name, img) in zip(axes.flatten(), binarizations.items()):
    ax.imshow(img, cmap='gray')
    ax.set_title(name)
    ax.axis('off')
plt.tight_layout()
plt.show()

kernel = np.ones((15, 15), np.uint8)
road_images = {}
print(f"\n{'Метод':<22} | {'Топ-5 площадей контуров':<42} | {'Крупнейший контур'}")
print('-' * 95)

for name, binary in binarizations.items():
    binary_inv = cv2.bitwise_not(binary)
    closed = cv2.morphologyEx(binary_inv, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        print(f"{name:<22} | {'нет контуров':<42} | -")
        road_images[name] = None
        continue

    areas = sorted([int(cv2.contourArea(c)) for c in contours], reverse=True)
    top5 = areas[:5]

    largest = max(contours, key=cv2.contourArea)
    largest_area = int(cv2.contourArea(largest))
    pct = 100 * largest_area / image_gray.size
    print(f"{name:<22} | {str(top5):<42} | {largest_area} px ({pct:.2f}%)")

    mask = np.zeros_like(binary)
    cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)
    road_images[name] = cv2.bitwise_and(image, image, mask=mask)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for ax, (name, _) in zip(axes.flatten(), binarizations.items()):
    img = road_images.get(name)
    if img is None:
        ax.imshow(binarizations[name], cmap='gray')
        ax.set_title(f'{name} (нет контуров)')
    else:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f'Дорога: {name}')
    ax.axis('off')
plt.tight_layout()
plt.show()

result_road = image.copy()
result_road[bin_adaptive_inv == 255] = (0, 0, 255)
plt.imshow(cv2.cvtColor(result_road, cv2.COLOR_BGR2RGB))
plt.title('Дорожная полоса — простое выделение (Adaptive INV, C=30)')
plt.axis('off')
plt.show()