import cv2
import numpy as np

def watershed_segmentation(image):
    filtered = cv2.bilateralFilter(image, d=5, sigmaColor=30, sigmaSpace=20)
    
    # 转换为 uint8 类型
    filtered = np.uint8(filtered)
    
    _, binary = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((1, 1), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, foreground = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    foreground = np.uint8(foreground)

    background = cv2.dilate(opening, kernel, iterations=3)
    unknown = cv2.subtract(background, foreground)

    num_labels, markers = cv2.connectedComponents(foreground)
    
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), markers)
    segmented = np.zeros_like(image)
    segmented[markers > 1] = 255

    return segmented


def get_min_bounding_rect_center(segmented_image):
    contours, _ = cv2.findContours(segmented_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        all_points = np.concatenate(contours)
        
        rect = cv2.minAreaRect(all_points)
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        center = tuple(np.int32(rect[0]))
        return box, center
    else:
        return None, None

# image = cv2.imread('datasets/mstar/val/bmp2/HB05036.jpeg', cv2.IMREAD_GRAYSCALE)

# image = cv2.resize(image, (128, 128))
# segmented_image = watershed_segmentation(image)
# bounding_box, center = get_min_bounding_rect_center(segmented_image)

# color_image = cv2.cvtColor(segmented_image, cv2.COLOR_GRAY2BGR)

# if bounding_box is not None:
#     cv2.polylines(color_image, [bounding_box], isClosed=True, color=(0, 255, 0), thickness=1)
#     cv2.circle(color_image, center, 1, (0, 0, 255), -1)
#     print(f"Center Coordinates: {center}")

# cv2.imwrite('figure1/bmp2.png', color_image)