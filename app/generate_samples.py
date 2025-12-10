#!/usr/bin/env python3
"""Generate sample images for demo."""

import numpy as np
import cv2
from pathlib import Path

output_dir = Path('app/assets/samples')
output_dir.mkdir(parents=True, exist_ok=True)

# Sample 1: Landscape with details
img1 = np.zeros((128, 192, 3), dtype=np.uint8)
for i in range(50):
    img1[i, :] = [100 + i, 150 + i, 200 + i//2]
img1[50:, :] = [139, 90, 43]
pts = np.array([[0, 50], [50, 30], [100, 50], [0, 50]])
cv2.fillPoly(img1, [pts], (101, 67, 33))
pts = np.array([[80, 50], [140, 25], [190, 50], [80, 50]])
cv2.fillPoly(img1, [pts], (85, 53, 25))
cv2.rectangle(img1, (30, 70), (35, 90), (101, 67, 33), -1)
cv2.circle(img1, (32, 65), 8, (34, 139, 34), -1)
cv2.imwrite(str(output_dir / 'sample_landscape.jpg'), img1)

# Sample 2: Text and sharp edges
img2 = np.ones((100, 200, 3), dtype=np.uint8) * 240
cv2.putText(img2, 'SUPER', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
cv2.putText(img2, 'RESOLUTION', (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
cv2.rectangle(img2, (5, 5), (195, 95), (0, 0, 0), 2)
cv2.imwrite(str(output_dir / 'sample_text.jpg'), img2)

# Sample 3: Pattern and texture
img3 = np.zeros((120, 120, 3), dtype=np.uint8)
for i in range(0, 120, 15):
    cv2.line(img3, (i, 0), (i, 120), (100, 100, 100), 1)
    cv2.line(img3, (0, i), (120, i), (100, 100, 100), 1)
for i in range(10, 110, 20):
    cv2.circle(img3, (i, i), 5, (255, 0, 0), -1)
    cv2.circle(img3, (120-i, i), 5, (0, 255, 0), -1)
cv2.imwrite(str(output_dir / 'sample_pattern.jpg'), img3)

# Sample 4: Portrait-like
img4 = np.ones((140, 100, 3), dtype=np.uint8) * 220
cv2.circle(img4, (50, 50), 30, (255, 220, 177), -1)
cv2.circle(img4, (42, 45), 3, (0, 0, 0), -1)
cv2.circle(img4, (58, 45), 3, (0, 0, 0), -1)
cv2.ellipse(img4, (50, 58), (10, 6), 0, 0, 180, (0, 0, 0), 1)
cv2.ellipse(img4, (50, 30), (32, 25), 0, 180, 360, (101, 67, 33), -1)
cv2.rectangle(img4, (30, 80), (70, 130), (100, 100, 255), -1)
cv2.imwrite(str(output_dir / 'sample_portrait.jpg'), img4)

print('✓ Created 4 sample images')
