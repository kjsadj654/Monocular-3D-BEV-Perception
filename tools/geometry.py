import numpy as np
import cv2

def get_3d_box_corners(h, w, l, x, y, z, ry):
    R = np.array([
        [np.cos(ry), 0, np.sin(ry)],
        [0, 1, 0],
        [-np.sin(ry), 0, np.cos(ry)]
    ])
    x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
    y_corners = [0, 0, 0, 0, -h, -h, -h, -h]
    z_corners = [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]
    corners_3d = np.dot(R, np.vstack([x_corners, y_corners, z_corners]))
    corners_3d[0, :] += x
    corners_3d[1, :] += y
    corners_3d[2, :] += z
    return corners_3d

def project_3d_to_image(corners_3d, P2):
    corners_3d_hom = np.vstack((corners_3d, np.ones((1, corners_3d.shape[1]))))
    corners_2d_hom = np.dot(P2, corners_3d_hom)
    u = corners_2d_hom[0, :] / corners_2d_hom[2, :]
    v = corners_2d_hom[1, :] / corners_2d_hom[2, :]
    return np.vstack((u, v)).T.astype(np.int32)

def draw_3d_box(image, corners_2d, color=(0, 255, 0), thickness=2):
    lines = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    for start, end in lines:
        cv2.line(image, tuple(corners_2d[start]), tuple(corners_2d[end]), color, thickness)
    return image

def draw_bev(predictions, bev_size=(375, 320), scale=6):
    bev_img = np.zeros((bev_size[0], bev_size[1], 3), dtype=np.uint8)
    ego_x, ego_y = bev_size[1] // 2, bev_size[0] - 25
    cv2.circle(bev_img, (ego_x, ego_y), 6, (0, 0, 255), -1)
    for dist in [10, 20, 30, 40]:
        r = int(dist * scale)
        cv2.circle(bev_img, (ego_x, ego_y), r, (60, 60, 60), 1)
        cv2.putText(bev_img, f"{dist}m", (ego_x + 4, ego_y - r), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
    for pred in predictions:
        x, z = pred['x'], pred['z']
        u = int(ego_x + x * scale)
        v = int(ego_y - z * scale)
        if 0 <= u < bev_size[1] and 0 <= v < bev_size[0]:
            cv2.circle(bev_img, (u, v), 5, (0, 255, 0), -1)
            cv2.putText(bev_img, f"{z:.1f}m", (u + 6, v), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    return bev_img
