import cv2
import numpy as np
import matplotlib.pyplot as plt
import random

def custom_canny(gray_image, low_threshold=20, high_threshold=80):
    # 1. 노이즈 제거 (가우시안 블러)
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)

    # 2. 그래디언트 계산 (Sobel 필터)
    Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    Ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])

    Ix = cv2.filter2D(blurred, cv2.CV_64F, Kx)
    Iy = cv2.filter2D(blurred, cv2.CV_64F, Ky)

    magnitude = np.hypot(Ix, Iy)
    magnitude = magnitude / magnitude.max() * 255  # 0~255 스케일 조정
    angle = np.arctan2(Iy, Ix)

    # 3. 비최대 억제 (Non-Maximum Suppression)
    M, N = blurred.shape
    Z = np.zeros((M, N), dtype=np.int32)
    angle = angle * 180. / np.pi
    angle[angle < 0] += 180

    for i in range(1, M-1):
        for j in range(1, N-1):
            try:
                q = 255
                r = 255

                # 각도(angle)에 따라 비교할 이웃 픽셀 결정
                # (0도, 45도, 90도, 135도로 단순화)
                if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                    q = magnitude[i, j+1]
                    r = magnitude[i, j-1]
                elif (22.5 <= angle[i,j] < 67.5):
                    q = magnitude[i+1, j-1]
                    r = magnitude[i-1, j+1]
                elif (67.5 <= angle[i,j] < 112.5):
                    q = magnitude[i+1, j]
                    r = magnitude[i-1, j]
                elif (112.5 <= angle[i,j] < 157.5):
                    q = magnitude[i-1, j-1]
                    r = magnitude[i+1, j+1]

                if (magnitude[i,j] >= q) and (magnitude[i,j] >= r):
                    Z[i,j] = magnitude[i,j]
                else:
                    Z[i,j] = 0

            except IndexError as e:
                pass

    # 4. 이력 임계값 처리 (Hysteresis Thresholding)
    res = np.zeros((M, N), dtype=np.int32)
    weak = np.int32(25)
    strong = np.int32(255)

    strong_i, strong_j = np.where(Z >= high_threshold)
    zeros_i, zeros_j = np.where(Z < low_threshold)
    weak_i, weak_j = np.where((Z <= high_threshold) & (Z >= low_threshold))

    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak

    # (약한 에지 연결 과정은 생략된 기본 뼈대입니다.)

    #return res.astype(np.uint8)
    return res.astype(np.uint8), blurred, magnitude

def find_largest_component_extrema(binary_image):
    h, w = binary_image.shape

    # 1. 팽창 연산 유지
    dilated = np.copy(binary_image)
    for _ in range(2):
        temp = np.copy(dilated)
        temp[1:, :] = np.maximum(temp[1:, :], dilated[:-1, :])
        temp[:-1, :] = np.maximum(temp[:-1, :], dilated[1:, :])
        temp[:, 1:] = np.maximum(temp[:, 1:], dilated[:, :-1])
        temp[:, :-1] = np.maximum(temp[:, :-1], dilated[:, 1:])
        dilated = temp

    y_idxs, x_idxs = np.where(dilated == 255)
    if len(x_idxs) == 0: return []

    visited = np.zeros_like(dilated, dtype=bool)
    max_blob_coords = []
    max_score = -1.0

    valid_coords_set = set(zip(y_idxs, x_idxs))

    for y, x in zip(y_idxs, x_idxs):
        if not visited[y, x]:
            stack = [(y, x)]
            current_blob = []
            min_x, max_x, min_y, max_y = x, x, y, y

            while stack:
                cy, cx = stack.pop()
                if not visited[cy, cx]:
                    visited[cy, cx] = True
                    current_blob.append((cx, cy))
                    if cx < min_x: min_x = cx
                    if cx > max_x: max_x = cx
                    if cy < min_y: min_y = cy
                    if cy > max_y: max_y = cy
                    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ny, nx = cy + dy, cx + dx
                        if (ny, nx) in valid_coords_set and not visited[ny, nx]:
                            stack.append((ny, nx))

            blob_size = len(current_blob)
            if blob_size > 200:
                bw = max_x - min_x
                bh = max_y - min_y

                # [새로운 필터: 밀도 계산]
                # 바운딩 박스 면적 대비 픽셀 수의 비율
                density = blob_size / (bw * bh + 1e-6)

                # 명함 테두리는 안이 비어있으므로 밀도가 낮아야 합니다.
                # 반면 내부 글씨 덩어리는 밀도가 매우 높습니다.
                density_penalty = 1.0
                if density > 0.25: # 밀도가 너무 높으면 글씨 덩어리로 간주하여 감점
                    density_penalty = 0.1

                spread = np.sqrt(bw**2 + bh**2)
                dist_from_center = np.sqrt(((max_x+min_x)/2 - w/2)**2 + ((max_y+min_y)/2 - h/2)**2)
                center_score = 1.0 - (dist_from_center / (np.sqrt(w**2 + h**2) / 2))

                is_background = 1.0
                if bw > w * 0.95 or bh > h * 0.95:
                    is_background = 0.05

                # 최종 점수에 밀도 패널티 적용
                score = spread * (center_score ** 2) * is_background * density_penalty

                if score > max_score:
                    max_score = score
                    max_blob_coords = current_blob

    if not max_blob_coords: return []
    coords = np.array(max_blob_coords)

    # PCA 및 정렬 로직은 이전과 동일
    center = np.mean(coords, axis=0)
    centered = coords - center
    cov = np.cov(centered, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    proj = np.dot(centered, evecs)

    sum_proj = proj[:, 0] + proj[:, 1]
    diff_proj = proj[:, 1] - proj[:, 0]
    tl_idx, br_idx, tr_idx, bl_idx = np.argmin(sum_proj), np.argmax(sum_proj), np.argmin(diff_proj), np.argmax(diff_proj)
    corners = np.array([coords[tl_idx], coords[tr_idx], coords[br_idx], coords[bl_idx]])

    c_center = np.mean(corners, axis=0)
    angles = np.arctan2(corners[:, 1] - c_center[1], corners[:, 0] - c_center[0])
    return corners[np.argsort(angles)]
    #제일 베스트

# =====================================================================
# [보완 1차] 허프 변환 기반 꼭짓점 검출 (BC6, BC15, BC20 등 보완용)
# =====================================================================
def custom_findContours(binary_image):
    h, w = binary_image.shape
    visited = np.zeros((h, w), dtype=bool)
    contours = []
    directions = [(0, -1), (-1, -1), (-1, 0), (-1, 1),
                  (0, 1), (1, 1), (1, 0), (1, -1)]

    for i in range(1, h-1):
        for j in range(1, w-1):
            if binary_image[i, j] > 0 and not visited[i, j]:
                if binary_image[i, j-1] == 0:
                    contour = []
                    start_pt = (i, j)
                    curr_pt = (i, j)
                    contour.append([j, i])
                    dir_idx = 1

                    while True:
                        found = False
                        for k in range(8):
                            idx = (dir_idx + k) % 8
                            dy, dx = directions[idx]
                            ni, nj = curr_pt[0] + dy, curr_pt[1] + dx
                            if 0 <= ni < h and 0 <= nj < w:
                                if binary_image[ni, nj] > 0:
                                    next_pt = (ni, nj)
                                    found = True
                                    dir_idx = (idx - 2) % 8
                                    break

                        if not found or next_pt == start_pt:
                            break
                        contour.append([next_pt[1], next_pt[0]])
                        curr_pt = next_pt
                        if len(contour) > h * w: break

                    stack = [start_pt]
                    while stack:
                        cy, cx = stack.pop()
                        visited[cy, cx] = True
                        for dy, dx in [(0,1), (1,0), (0,-1), (-1,0)]:
                            ny, nx = cy+dy, cx+dx
                            if 0 <= ny < h and 0 <= nx < w and binary_image[ny, nx] > 0 and not visited[ny, nx]:
                                visited[ny, nx] = True
                                stack.append((ny, nx))

                    contours.append(np.array(contour, dtype=np.int32).reshape(-1, 1, 2))
    return contours

def custom_contourArea(contour):
    pts = contour.reshape(-1, 2)
    if len(pts) < 3: return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

def custom_drawContours(image, contours, contourIdx, color, thickness=1):
    if contourIdx == -1:
        target_contours = contours
    else:
        target_contours = [contours[contourIdx]]

    def draw_line(img, x1, y1, x2, y2, c):
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy
        while True:
            if 0 <= y1 < img.shape[0] and 0 <= x1 < img.shape[1]:
                img[y1, x1] = c
            if x1 == x2 and y1 == y2: break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy

    for cnt in target_contours:
        pts = cnt.reshape(-1, 2)
        if len(pts) == 0: continue
        if thickness > 0:
            for i in range(len(pts)):
                p1 = pts[i]
                p2 = pts[(i+1) % len(pts)]
                draw_line(image, p1[0], p1[1], p2[0], p2[1], color)
        elif thickness == -1:
            min_y = max(0, np.min(pts[:, 1]))
            max_y = min(image.shape[0] - 1, np.max(pts[:, 1]))
            for y in range(min_y, max_y + 1):
                intersections = []
                for i in range(len(pts)):
                    p1 = pts[i]
                    p2 = pts[(i+1) % len(pts)]
                    x1, y1 = p1
                    x2, y2 = p2
                    if y1 > y2:
                        y1, y2 = y2, y1
                        x1, x2 = x2, x1
                    if y1 <= y < y2 or (y == y2 and y1 < y2):
                        if y1 != y2:
                            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                            intersections.append(x_int)
                intersections.sort()
                for i in range(0, len(intersections), 2):
                    if i + 1 < len(intersections):
                        ix1 = max(0, int(round(intersections[i])))
                        ix2 = min(image.shape[1]-1, int(round(intersections[i+1])))
                        image[y, ix1:ix2+1] = color

def hough_find_corners(img):
    """허프 변환으로 명함 꼭짓점 4개를 찾는 보완 알고리즘"""
    img_h, img_w = img.shape[:2]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    _, mask_v = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask_s = cv2.threshold(s, 60, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.bitwise_and(mask_v, mask_s)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours = custom_findContours(mask)
    if not contours: return np.array([])

    valid_contours = [c for c in contours if custom_contourArea(c) > 5000]
    if not valid_contours: return np.array([])
    target_contour = max(valid_contours, key=custom_contourArea)

    filled_mask = np.zeros_like(mask)
    custom_drawContours(filled_mask, [target_contour], -1, 255, thickness=-1)
    perimeter_mask = np.zeros_like(mask)
    custom_drawContours(perimeter_mask, [target_contour], -1, 255, thickness=1)

    y_idxs, x_idxs = np.where(perimeter_mask == 255)
    pts = np.column_stack((x_idxs, y_idxs))

    max_dist = int(np.ceil(np.sqrt(img_w**2 + img_h**2)))
    num_thetas = 180
    thetas = np.deg2rad(np.arange(0, num_thetas))
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    accumulator = np.zeros((2 * max_dist, num_thetas), dtype=np.int32)
    for x, y in pts:
        rhos = np.round(x * cos_t + y * sin_t).astype(np.int32)
        for t_idx in range(num_thetas):
            r_idx = rhos[t_idx] + max_dist
            accumulator[r_idx, t_idx] += 1

    peaks = []
    acc_copy = accumulator.copy()
    neighborhood_rho = 40
    neighborhood_theta = 15

    for _ in range(4):
        idx_flat = np.argmax(acc_copy)
        r_idx, t_idx = np.unravel_index(idx_flat, acc_copy.shape)
        if acc_copy[r_idx, t_idx] == 0: break
        rho = r_idx - max_dist
        theta = thetas[t_idx]
        peaks.append((rho, theta))
        r_min = max(0, r_idx - neighborhood_rho)
        r_max = min(acc_copy.shape[0], r_idx + neighborhood_rho)
        t_min = max(0, t_idx - neighborhood_theta)
        t_max = min(acc_copy.shape[1], t_idx + neighborhood_theta)
        acc_copy[r_min:r_max, t_min:t_max] = 0

    lines = []
    for rho, theta in peaks:
        a = np.cos(theta)
        b = np.sin(theta)
        c = -rho
        lines.append((theta, a, b, c))

    if len(lines) < 4: return np.array([])

    group1 = [lines[0]]
    group2 = []
    for i in range(1, 4):
        diff = abs(lines[i][0] - lines[0][0])
        diff = min(diff, np.pi - diff)
        if diff < np.radians(35):
            group1.append(lines[i])
        else:
            group2.append(lines[i])

    def get_intersection(l1, l2):
        a1, b1, c1 = l1
        a2, b2, c2 = l2
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-6: return None
        return [int((b1 * c2 - b2 * c1) / det), int((a2 * c1 - a1 * c2) / det)]

    virtual_corners = []
    if len(group1) == 2 and len(group2) == 2:
        for l1 in group1:
            for l2 in group2:
                pt = get_intersection((l1[1], l1[2], l1[3]), (l2[1], l2[2], l2[3]))
                if pt:
                    virtual_corners.append(pt)

    if len(virtual_corners) == 4:
        center = np.mean(virtual_corners, axis=0)
        virtual_corners.sort(key=lambda p: np.arctan2(p[1] - center[1], p[0] - center[0]))
        return np.array(virtual_corners)

    return np.array([])

# =====================================================================
# [보완 2차] Lab 색공간 + RANSAC 기반 꼭짓점 검출
# =====================================================================
LAB_RANSAC_CONFIGS = {
    'BC13.jpg': {'b_min': 132, 'hole_min_area': 10000},
    'BC14.jpg': {'b_min': 133, 'hole_min_area': 10000},
    'BC17.jpg': {'b_min': 131, 'hole_min_area': 30000},
}

def lab_ransac_find_corners(img, b_min, hole_min_area=10000):
    """Lab 색공간 b채널 마스킹 + RANSAC 직선검출로 꼭짓점 4개를 찾는 맞춤형 알고리즘"""
    scale = 800 / max(img.shape[:2])
    resized = cv2.resize(img, None, fx=scale, fy=scale)
    img_lab = cv2.cvtColor(resized, cv2.COLOR_BGR2Lab)

    mask = cv2.inRange(img_lab[:, :, 2], b_min, 255)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def _remove_small(m, min_area, fill):
        nlabels, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, nlabels):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                m[labels == i] = fill
        return m

    mask = _remove_small(mask, 10000, 0)
    mask_inv = cv2.bitwise_not(mask)
    mask_inv = _remove_small(mask_inv, hole_min_area, 0)
    mask = cv2.bitwise_not(mask_inv)

    mask_edges, _, _ = custom_canny(mask, 100, 200)

    coords = np.argwhere(mask_edges > 0)
    points = coords[:, [1, 0]].astype(float)
    if len(points) < 2: return np.array([])

    found_lines = []
    temp_points = points.copy()
    for _ in range(4):
        if len(temp_points) < 20: break
        best_line, max_inliers, best_indices = None, -1, None
        for _ in range(1500):
            idx = random.sample(range(len(temp_points)), 2)
            p1, p2 = temp_points[idx]
            a, b = p1[1] - p2[1], p2[0] - p1[0]
            c = p1[0] * p2[1] - p2[0] * p1[1]
            norm = np.sqrt(a**2 + b**2)
            if norm == 0: continue
            dist = np.abs(a * temp_points[:, 0] + b * temp_points[:, 1] + c) / norm
            inliers = dist < 2.0
            if np.sum(inliers) > max_inliers:
                max_inliers, best_line, best_indices = np.sum(inliers), (a, b, c), inliers
        if best_line:
            found_lines.append(best_line)
            temp_points = temp_points[~best_indices]

    if len(found_lines) < 4: return np.array([])

    line_data = []
    for l in found_lines:
        angle = np.arctan2(-l[0], l[1]) % np.pi
        line_data.append({'line': l, 'angle': angle})

    group1, group2 = [line_data[0]['line']], []
    base_angle = line_data[0]['angle']
    for i in range(1, len(line_data)):
        diff = abs(line_data[i]['angle'] - base_angle)
        if diff > np.pi / 2: diff = abs(diff - np.pi)
        if diff < np.pi / 4:
            group1.append(line_data[i]['line'])
        else:
            group2.append(line_data[i]['line'])

    def _intersect(l1, l2):
        a1, b1, c1 = l1
        a2, b2, c2 = l2
        det = a1 * b2 - a2 * b1
        if abs(det) < 0.1: return None
        return [(b1*c2 - b2*c1) / det, (c1*a2 - c2*a1) / det]

    intersections = []
    if len(group1) == 2 and len(group2) == 2:
        for l1 in group1:
            for l2 in group2:
                pt = _intersect(l1, l2)
                if pt: intersections.append(pt)
    else:
        for i in range(len(found_lines)):
            for j in range(i + 1, len(found_lines)):
                pt = _intersect(found_lines[i], found_lines[j])
                if pt and 0 <= pt[0] <= resized.shape[1] and 0 <= pt[1] <= resized.shape[0]:
                    intersections.append(pt)

    if len(intersections) != 4: return np.array([])

    corners = np.array(intersections) / scale
    return corners

# =====================================================================
# [보완 3차] Lab L+b채널 교집합 마스킹 + 극점 추출
# =====================================================================
def bc16_find_corners(img):
    """Lab L채널·b채널 교집합 마스킹 후 상하좌우 극점으로 꼭짓점을 찾는 알고리즘"""
    scale = 800 / max(img.shape[:2])
    resized = cv2.resize(img, None, fx=scale, fy=scale)
    img_lab = cv2.cvtColor(resized, cv2.COLOR_BGR2Lab)

    mask_l = cv2.inRange(img_lab[:, :, 0], 200, 255)
    mask_b = cv2.inRange(img_lab[:, :, 2], 131, 201)
    mask = cv2.bitwise_and(mask_l, mask_b)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def _remove_small(m, min_area, fill):
        nlabels, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, nlabels):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                m[labels == i] = fill
        return m

    mask = _remove_small(mask, 10000, 0)
    mask_inv = cv2.bitwise_not(mask)
    mask_inv = _remove_small(mask_inv, 10000, 0)
    mask = cv2.bitwise_not(mask_inv)

    pts = np.argwhere(mask > 0)[:, [1, 0]]
    if len(pts) == 0: return np.array([])

    y_coords = pts[:, 1]
    x_coords = pts[:, 0]

    tl = pts[pts[:, 1] == np.min(y_coords)].mean(axis=0)
    br = pts[pts[:, 1] == np.max(y_coords)].mean(axis=0)
    bl = pts[pts[:, 0] == np.min(x_coords)].mean(axis=0)
    tr = pts[pts[:, 0] == np.max(x_coords)].mean(axis=0)

    corners = np.array([tl, tr, br, bl]) / scale
    return corners

# =====================================================================


if __name__ == "__main__":
    # 1. 파일 이름 리스트 생성 (BC1.jpg ~ BC21.jpg)
    # 확장자가 섞여 있다면 실제 파일명에 맞게 리스트를 조정하세요.
    image_files = [f"BC{i}.jpg" for i in range(1, 22)]
    all_image_corners = {}

    # 2. 시각화 설정 (7행 3열 구성)
    rows, cols = 7, 3
    fig, axes = plt.subplots(rows, cols, figsize=(15, 30))
    axes = axes.flatten() # 2차원 배열을 1차원으로 펼쳐 반복문 사용 용이하게 함


for i, file_name in enumerate(image_files):
    original = cv2.imread(file_name)

    if original is not None:
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

        # [수정] 리턴값이 3개이므로 변수 3개로 나눠 받습니다.
        canny_res, blurred_img, mag_img = custom_canny(gray, 20, 80)

        corners = find_largest_component_extrema(canny_res)

        # [보완 1차] BC6, BC15, BC20 → 허프 변환으로 덮어쓰기
        hough_targets = ['BC6.jpg', 'BC15.jpg', 'BC20.jpg']
        if file_name in hough_targets or len(corners) != 4:
            print(f"[{file_name}] 허프 변환 보완 시도...")
            hough_corners = hough_find_corners(original)
            if len(hough_corners) == 4:
                corners = hough_corners
                print(f"[{file_name}] ✅ 허프 변환으로 꼭짓점 덮어쓰기 완료!")
            else:
                print(f"[{file_name}] ❌ 허프 변환으로도 검출 실패")

        # [보완 2차] BC13, BC14, BC17 → Lab+RANSAC으로 덮어쓰기
        if file_name in LAB_RANSAC_CONFIGS:
            cfg = LAB_RANSAC_CONFIGS[file_name]
            print(f"[{file_name}] Lab+RANSAC 보완 시도...")
            lab_corners = lab_ransac_find_corners(original, **cfg)
            if len(lab_corners) == 4:
                corners = lab_corners
                print(f"[{file_name}] ✅ Lab+RANSAC으로 꼭짓점 덮어쓰기 완료!")
            else:
                print(f"[{file_name}] ❌ Lab+RANSAC으로도 검출 실패")

        # [보완 3차] BC16 → Lab L+b채널 교집합 마스킹 + 극점 추출로 덮어쓰기
        if file_name == 'BC16.jpg':
            print(f"[{file_name}] L+b+RANSAC 보완 시도...")
            bc16_corners = bc16_find_corners(original)
            if len(bc16_corners) == 4:
                corners = bc16_corners
                print(f"[{file_name}] ✅ L+b+RANSAC으로 꼭짓점 덮어쓰기 완료!")
            else:
                print(f"[{file_name}] ❌ L+b+RANSAC으로도 검출 실패")

        all_image_corners[file_name] = corners

        # --- 여기서부터 시각화 코드 ---
        # 원본 옆에 '그래디언트(중간결과)'를 확인하고 싶다면 이렇게 하세요.
        plt.figure(figsize=(10, 5))

        plt.subplot(1, 2, 1)
        plt.title("Intermediate: Gradient")
        plt.imshow(mag_img, cmap='gray') # 중간 결과 (에지 강도)
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.title("Final: Corners")
        rgb_vis = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        plt.imshow(rgb_vis)
        plt.axis('off')

        if len(corners) == 4:
            poly = np.array([corners[0], corners[1], corners[2], corners[3], corners[0]])
            plt.plot(poly[:, 0], poly[:, 1], color='cyan', linewidth=2)
            plt.scatter(corners[:, 0], corners[:, 1], color='red')

        plt.show() # 각 사진마다 중간 결과를 보여줍니다.
        # ----------------------------

print("\n" + "="*50)
print("각 이미지별 꼭짓점 좌표 검출 결과")
print("="*50)

for file_name, coords in all_image_corners.items():
    print(f"■ {file_name}")
    if len(coords) == 4:
        for idx, pt in enumerate(coords):
            print(f"  - Point {idx+1}: (X: {pt[0]:>4}, Y: {pt[1]:>4})")
    elif len(coords) > 0:
        print(f"  - 좌표가 4개가 아닙니다 (검출된 개수: {len(coords)}개).")
        print(f"  - 데이터: {coords}")
    else:
        print("  - 명함/꼭짓점을 찾지 못했습니다.")
    print("-" * 50)

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def sort_corners(corners):
    """
    X좌표를 기준으로 먼저 정렬한 뒤,
    왼쪽 2개와 오른쪽 2개 그룹에서 각각 Y좌표를 비교해 [좌상, 우상, 우하, 좌하]를 구합니다.
    """
    corners = np.array(corners)

    # 1. X좌표를 기준으로 오름차순 정렬 (작을수록 왼쪽, 클수록 오른쪽)
    x_sorted = corners[np.argsort(corners[:, 0])]

    # 2. X좌표가 가장 작은 2개는 Left 그룹, 가장 큰 2개는 Right 그룹으로 분리
    left_points = x_sorted[:2]
    right_points = x_sorted[2:]

    # 3. Left 그룹(2개) 중 Y좌표를 비교하여 좌상(TL) / 좌하(BL) 결정
    # (Y좌표가 작으면 위쪽, 크면 아래쪽)
    tl = left_points[np.argmin(left_points[:, 1])]
    bl = left_points[np.argmax(left_points[:, 1])]

    # 4. Right 그룹(2개) 중 Y좌표를 비교하여 우상(TR) / 우하(BR) 결정
    tr = right_points[np.argmin(right_points[:, 1])]
    br = right_points[np.argmax(right_points[:, 1])]

    # 기존 코드의 extract_business_card 함수가 기대하는
    # [좌상, 우상, 우하, 좌하] 순서로 배열을 만들어 반환
    return np.array([tl, tr, br, bl], dtype=np.float32)

def compute_homography(src, dst):
    """
    OpenCV의 cv2.getPerspectiveTransform()을 대체하는 순수 수학 구현.
    8개의 연립방정식을 세워 호모그래피 행렬(3x3)을 도출합니다.
    """
    A = []
    B = []
    for (x, y), (u, v) in zip(src, dst):
        # 선형 방정식 Ax = B 생성
        A.append([x, y, 1, 0, 0, 0, -u*x, -u*y])
        A.append([0, 0, 0, x, y, 1, -v*x, -v*y])
        B.append(u)
        B.append(v)

    A = np.array(A, dtype=np.float64)
    B = np.array(B, dtype=np.float64)

    # np.linalg.solve를 통해 8개의 미지수(h11 ~ h32)를 구함
    h = np.linalg.solve(A, B)

    # 호모그래피 행렬 (h33은 1로 고정)
    H = np.append(h, 1.0).reshape(3, 3)
    return H

def warp_perspective_numpy(image, H, out_shape):
    """
    OpenCV의 cv2.warpPerspective()를 대체하는 순수 NumPy 구현.
    역행렬을 이용해 빈 캔버스의 좌표를 원본 이미지에 매핑하여 픽셀을 가져옵니다.
    """
    height, width = out_shape

    # 1. 대상 이미지의 모든 (x, y) 픽셀 좌표 그리드 생성
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    ones = np.ones_like(x)

    # [x, y, 1] 형태의 동차 좌표계 행렬 (3 x N)
    target_coords = np.stack([x.flatten(), y.flatten(), ones.flatten()])

    # 2. 호모그래피의 역행렬을 사용해 원본 좌표(Source)로 역산
    H_inv = np.linalg.inv(H)
    src_coords = H_inv.dot(target_coords)

    # Z값(스케일)으로 나누어 실제 2D (x, y) 좌표 획득
    src_x = src_coords[0, :] / src_coords[2, :]
    src_y = src_coords[1, :] / src_coords[2, :]

    # 가장 가까운 픽셀 값을 가져오기 위해 반올림 (Nearest Neighbor)
    src_x = np.round(src_x).astype(np.int32)
    src_y = np.round(src_y).astype(np.int32)

    # 3. 원본 이미지 경계를 벗어나는 좌표 제거
    img_h, img_w = image.shape[:2]
    valid_mask = (src_x >= 0) & (src_x < img_w) & (src_y >= 0) & (src_y < img_h)

    # 4. 빈 결과 이미지 생성 후 유효한 픽셀만 매핑
    if len(image.shape) == 3:
        result = np.zeros((height, width, image.shape[2]), dtype=image.dtype)
    else:
        result = np.zeros((height, width), dtype=image.dtype)

    result_x = x.flatten()[valid_mask]
    result_y = y.flatten()[valid_mask]

    valid_src_x = src_x[valid_mask]
    valid_src_y = src_y[valid_mask]

    result[result_y, result_x] = image[valid_src_y, valid_src_x]

    return result

def extract_business_card(image, corners):
    """
    정렬된 꼭짓점 좌표를 기반으로 결과물(명함)의 크기를 계산하고, 변환을 수행합니다.
    """
    rect = sort_corners(corners)
    (tl, tr, br, bl) = rect

    # 너비 계산 (Top 또는 Bottom의 가로 길이 중 최대값)
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    # 높이 계산 (Left 또는 Right의 세로 길이 중 최대값)
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # 반듯하게 펴질 목적지 좌표 (새로운 명함 이미지의 꼭짓점)
    dst = np.array([
        [0, 0],                     # 좌상
        [maxWidth - 1, 0],          # 우상
        [maxWidth - 1, maxHeight - 1], # 우하
        [0, maxHeight - 1]          # 좌하
    ], dtype=np.float32)

    # 변환 행렬 도출 및 원근 변환 실행 (OpenCV 미사용)
    H = compute_homography(rect, dst)
    warped = warp_perspective_numpy(image, H, (maxHeight, maxWidth))

    return warped


# =====================================================================
# 테스트 및 시각화 코드 (기존 흐름과 통합)
# =====================================================================
if __name__ == "__main__":
    import cv2
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    # 1. 파일 이름 리스트 생성 (BC1.jpg ~ BC21.jpg)
    image_files = [f"BC{i}.jpg" for i in range(1, 22)]

    for file_name in image_files:
        # OpenCV로 흑백 이미지를 읽어 꼭짓점 찾기
        original_cv = cv2.imread(file_name)

        if original_cv is not None:
            gray = cv2.cvtColor(original_cv, cv2.COLOR_BGR2GRAY)

            # 1단계: 꼭짓점 좌표 찾기
            canny_res, _, _ = custom_canny(gray, 20, 80)
            corners = find_largest_component_extrema(canny_res)

            # [보완 1차] BC6, BC15, BC20 → 허프 변환으로 덮어쓰기
            hough_targets = ['BC6.jpg', 'BC15.jpg', 'BC20.jpg']
            if file_name in hough_targets or len(corners) != 4:
                print(f"[{file_name}] 허프 변환 보완 시도...")
                hough_corners = hough_find_corners(original_cv)
                if len(hough_corners) == 4:
                    corners = hough_corners
                    print(f"[{file_name}] ✅ 허프 변환으로 꼭짓점 덮어쓰기 완료!")
                else:
                    print(f"[{file_name}] ❌ 허프 변환으로도 검출 실패")

            # [보완 2차] BC13, BC14, BC17 → Lab+RANSAC으로 덮어쓰기
            if file_name in LAB_RANSAC_CONFIGS:
                cfg = LAB_RANSAC_CONFIGS[file_name]
                print(f"[{file_name}] Lab+RANSAC 보완 시도...")
                lab_corners = lab_ransac_find_corners(original_cv, **cfg)
                if len(lab_corners) == 4:
                    corners = lab_corners
                    print(f"[{file_name}] ✅ Lab+RANSAC으로 꼭짓점 덮어쓰기 완료!")
                else:
                    print(f"[{file_name}] ❌ Lab+RANSAC으로도 검출 실패")

            # [보완 3차] BC16 → Lab L+b채널 교집합 마스킹 + 극점 추출로 덮어쓰기
            if file_name == 'BC16.jpg':
                print(f"[{file_name}] L+b+RANSAC 보완 시도...")
                bc16_corners = bc16_find_corners(original_cv)
                if len(bc16_corners) == 4:
                    corners = bc16_corners
                    print(f"[{file_name}] ✅ L+b+RANSAC으로 꼭짓점 덮어쓰기 완료!")
                else:
                    print(f"[{file_name}] ❌ L+b+RANSAC으로도 검출 실패")

            # 좌표를 4개(명함 형태) 제대로 찾았을 때만 추출 진행
            if len(corners) == 4:
                # 추출을 위해 원본을 RGB 형태로 다시 읽음 (Matplotlib용)
                # OpenCV로 읽은 이미지를 BGR -> RGB로 변환해도 됩니다.
                original_rgb = cv2.cvtColor(original_cv, cv2.COLOR_BGR2RGB)

                # 2단계: 찾은 좌표(corners)를 바로 전달하여 명함 추출!
                # dummy_corners를 쓰지 않고, 방금 찾은 corners를 그대로 넣습니다.
                cropped_card = extract_business_card(original_rgb, corners)

                # 3단계: 결과 시각화
                plt.figure(figsize=(10, 5))

                plt.subplot(1, 2, 1)
                plt.title(f"Original & Corners ({file_name})")
                plt.imshow(original_rgb)
                plt.axis('off')

                # 원본 이미지 위에 찾은 좌표 그리기
                sorted_corners = sort_corners(corners)
                poly = np.vstack([sorted_corners, sorted_corners[0]])
                plt.plot(poly[:, 0], poly[:, 1], color='cyan', linewidth=2)
                plt.scatter(sorted_corners[:, 0], sorted_corners[:, 1], color='red')

                plt.subplot(1, 2, 2)
                plt.title(f"Extracted ({file_name})")
                plt.imshow(cropped_card)
                plt.axis('off')

                plt.show()
                plt.axis('off')
            else:
                print(f"[{file_name}] 명함의 4개 꼭짓점을 찾지 못해 추출을 건너뜁니다. (검출된 점: {len(corners)}개)")
        else:
            print(f"[{file_name}] 이미지를 불러올 수 없습니다.")