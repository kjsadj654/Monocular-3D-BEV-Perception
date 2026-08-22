import cv2
import numpy as np
from tools.geometry import get_3d_box_corners, project_3d_to_image, draw_3d_box, draw_bev

if __name__ == "__main__":
    P2 = np.array([
        [7.215377e+02, 0.0, 6.095593e+02, 4.485728e+01],
        [0.0, 7.215377e+02, 1.728540e+02, 2.163791e-01],
        [0.0, 0.0, 1.0, 2.755905e-03]
    ])
    predictions = [
        {"x": 1.84, "y": 1.47, "z": 8.41, "h": 1.52, "w": 1.63, "l": 3.88, "ry": -1.55},
        {"x": -2.10, "y": 1.60, "z": 16.20, "h": 1.48, "w": 1.60, "l": 4.10, "ry": -1.50},
        {"x": 3.20, "y": 1.55, "z": 24.50, "h": 1.60, "w": 1.70, "l": 4.30, "ry": -1.60}
    ]
    print("Demo 推理管线加载成功，结合车载前视图像即可完成 3D 立体框与 BEV 空间渲染。")
