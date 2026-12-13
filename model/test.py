import cv2
import numpy as np


def find_motion_vector(gray1, gray2, x, y, block_size, search_range):
    height, width = gray1.shape
    block1 = gray1[y:y + block_size, x:x + block_size]
    block2 = gray2[y:y + block_size, x:x + block_size]

    min_sad = np.abs(block1 - block2).sum()
    best_dx, best_dy = 0, 0

    for dy in range(-search_range, search_range + 1):
        for dx in range(-search_range, search_range + 1):
            new_x = x + dx
            new_y = y + dy

            if new_x < 0 or new_y < 0:
                continue
            if new_x + block_size > width or new_y + block_size > height:
                continue

            block2 = gray2[new_y:new_y + block_size, new_x:new_x + block_size]
            sad = np.abs(block1 - block2).sum()

            if sad < min_sad:
                min_sad = sad
                best_dx, best_dy = dx, dy

    return best_dx, best_dy


def motion_estimation(image1, image2, block_size=16, search_range=8):
    if image1.shape != image2.shape:
        raise ValueError("Hai anh phai co cung kich thuoc")
    if block_size < 1 or search_range < 0:
        raise ValueError("block_size >= 1 va search_range >= 0")

    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY).astype(np.int16)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY).astype(np.int16)
    height, width = gray1.shape

    if block_size > min(height, width):
        raise ValueError("Kich thuoc khoi khong duoc lon hon anh")

    result = image1.copy()
    vectors = []

    for y in range(0, height - block_size + 1, block_size):
        for x in range(0, width - block_size + 1, block_size):
            dx, dy = find_motion_vector(
                gray1, gray2, x, y, block_size, search_range
            )

            vectors.append((x, y, dx, dy))

            center = (x + block_size // 2, y + block_size // 2)
            end = (center[0] + dx, center[1] + dy)

            if dx != 0 or dy != 0:
                cv2.arrowedLine(result, center, end, (0, 0, 255), 1)

    return vectors, result


def main():
    image1 = cv2.imread("frame1.png")
    image2 = cv2.imread("frame2.png")

    if image1 is None or image2 is None:
        raise ValueError("Khong doc duoc frame1.png hoac frame2.png")

    size = (640, 480)
    image1 = cv2.resize(image1, size)
    image2 = cv2.resize(image2, size)

    vectors, result = motion_estimation(
        image1, image2, block_size=16, search_range=8
    )

    for x, y, dx, dy in vectors:
        print(f"Khoi ({x}, {y}): dx = {dx}, dy = {dy}")

    if not cv2.imwrite("motion_vectors.png", result):
        raise OSError("Khong luu duoc anh ket qua")

    cv2.imshow("Motion Estimation", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()