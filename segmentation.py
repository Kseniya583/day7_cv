from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

import os
from PIL import Image
import numpy as np


os.makedirs("data/segmentation", exist_ok=True)


img_array = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
img = Image.fromarray(img_array)
img.save("data/segmentation/image.png")
print("Создано тестовое изображение: data/segmentation/image.png")


mask_array = np.zeros((512, 512), dtype=np.uint8)

mask_array[200:300, 200:300] = 1
mask = Image.fromarray(mask_array)
mask.save("data/segmentation/mask.png")
print("Создана тестовая маска: data/segmentation/mask.png")

image = np.asarray(Image.open("data/segmentation/image.png").convert("RGB"))
mask = np.asarray(Image.open("data/segmentation/mask.png"))



print("image:", image.shape, "mask:", mask.shape)
print("mask labels:", np.unique(mask))


plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Изображение")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(image)
plt.imshow(mask, alpha=0.45, cmap='jet')  # cmap='jet' для цветной маски
plt.title("Наложение эталонной маски")
plt.axis('off')

plt.tight_layout()
plt.savefig("segmentation_overlay.png", dpi=160)
plt.show()

print("Визуализация сохранена как segmentation_overlay.png")
