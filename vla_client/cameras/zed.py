########################################################################
#
# Copyright (c) 2022, STEREOLABS.
#
# All rights reserved.
#
########################################################################

from typing import List

import pyzed.sl as sl
import numpy as np
import cv2
from .base_camera import BaseCamera


OUTPUT_SIZE = 256


class ZEDCamera(BaseCamera):
    """
    Returns frames in the following order:
      0) left RGB  : (OUTPUT_SIZE, OUTPUT_SIZE, 3) uint8, RGB
      1) right RGB : (OUTPUT_SIZE, OUTPUT_SIZE, 3) uint8, RGB
      2) depth     : (OUTPUT_SIZE, OUTPUT_SIZE) float32, meters, aligned to LEFT
    """
    RESOLUTION = (720, 1280)  # H, W
    K_SIM = np.array([
        [730.0, 0., 640.],
        [0., 730.0, 360.],
        [0., 0., 1.],
    ], dtype=np.float32)
    FPS = 15

    def __init__(self, serial_number=None):
        self.zed = sl.Camera()

        init_params = sl.InitParameters()
        init_params.camera_resolution = sl.RESOLUTION.HD720
        init_params.sdk_verbose = 1
        init_params.camera_fps = self.FPS
        init_params.optional_settings_path = "res/zed_settings/"

        # --- enable depth (meters) ---
        init_params.depth_mode = sl.DEPTH_MODE.PERFORMANCE
        init_params.coordinate_units = sl.UNIT.METER

        if serial_number is not None and str(serial_number).strip() != "":
            init_params.set_from_serial_number(int(serial_number))

        err = self.zed.open(init_params)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Failed to open ZED camera: {err}")

        self.k_real_left = self._get_k('left')
        self.k_real_right = self._get_k('right')
        print(f"k_left:\n{self.k_real_left}")
        print(f"k_right:\n{self.k_real_right}")
        stereo_translation = self.zed.get_camera_information().camera_configuration.calibration_parameters.stereo_transform.get_translation().get()
        print(f"stereo_translation:\n{stereo_translation}")

        self.buffer_left = sl.Mat()
        self.buffer_right = sl.Mat()
        self.buffer_depth = sl.Mat()
        self.runtime_parameters = sl.RuntimeParameters()

        super().__init__(self.FPS)

    def _get_k(self, side):
        calibration_params = self.zed.get_camera_information().camera_configuration.calibration_parameters
        if side == 'left':
            cam = calibration_params.left_cam
        elif side == 'right':
            cam = calibration_params.right_cam
        else:
            raise ValueError(f"Invalid side: {side}. Must be 'left' or 'right'")
        return np.array([
            [cam.fx, 0, cam.cx],
            [0, cam.fy, cam.cy],
            [0, 0, 1]
        ], dtype=np.float32)

    def _get_frames(self) -> List[np.ndarray]:
        status = self.zed.grab(self.runtime_parameters)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED grab failed: {status}")

        # --- RGB ---
        self.zed.retrieve_image(self.buffer_left, sl.VIEW.LEFT)
        image_left = self.buffer_left.get_data()[:, :, :3][:, :, ::-1].copy()   # BGR -> RGB
        self.zed.retrieve_image(self.buffer_right, sl.VIEW.RIGHT)
        image_right = self.buffer_right.get_data()[:, :, :3][:, :, ::-1].copy()

        # check image size
        if image_left.shape[:2] != self.RESOLUTION or image_right.shape[:2] != self.RESOLUTION:
            raise RuntimeError(f"Unexpected ZED image shape: left={image_left.shape[:2]} right={image_right.shape[:2]} expected={self.RESOLUTION}")

        # --- DEPTH (aligned to LEFT), meters, float32 ---
        self.zed.retrieve_measure(self.buffer_depth, sl.MEASURE.DEPTH)
        depth = self.buffer_depth.get_data()
        if depth.ndim == 3:
            depth = depth[..., 0]
        depth = np.ascontiguousarray(depth.astype(np.float32, copy=False))

        # Adjust RGB into sim intrinsics + crop/resize
        image_left = self._adjust_image(image_left, self.k_real_left, self.K_SIM)
        image_right = self._adjust_image(image_right, self.k_real_right, self.K_SIM)

        # Adjust depth using the LEFT intrinsics (must match left RGB warp/crop)
        depth = self._adjust_depth(depth, self.k_real_left, self.K_SIM)

        return [image_left, image_right, depth]

    @staticmethod
    def list_cameras(self):
        raise NotImplementedError()

    def get_num_frames(self):
        return 3

    def _adjust_image(self, image: np.ndarray, k_real, k_sim) -> np.ndarray:
        # convert image from real camera to sim uncropped camera, still original size
        transform_mat = k_sim @ np.linalg.inv(k_real)
        image = cv2.warpAffine(
            image,
            transform_mat[:2],
            (image.shape[1], image.shape[0]),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE
        )

        # center crop and resize
        size_y, size_x, _ = image.shape
        start_x = size_x // 2 - size_y // 2
        start_y = 0
        new_image = image[start_y: start_y + size_y, start_x: start_x + size_y, :]
        res = cv2.resize(new_image, dsize=(OUTPUT_SIZE, OUTPUT_SIZE), interpolation=cv2.INTER_CUBIC)

        return np.array(res, dtype=np.uint8)

    def _adjust_depth(self, depth: np.ndarray, k_real, k_sim) -> np.ndarray:
        # Warp depth into sim intrinsics (same as left RGB), then crop/resize.
        # Keep invalids (nan/inf/<=0) as-is; downstream can mask.
        depth = np.ascontiguousarray(depth.astype(np.float32, copy=False))

        transform_mat = k_sim @ np.linalg.inv(k_real)
        depth_warp = cv2.warpAffine(
            depth,
            transform_mat[:2],
            (depth.shape[1], depth.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0
        )

        size_y, size_x = depth_warp.shape[:2]
        start_x = size_x // 2 - size_y // 2
        start_y = 0
        depth_crop = depth_warp[start_y: start_y + size_y, start_x: start_x + size_y]
        depth_res = cv2.resize(depth_crop, dsize=(OUTPUT_SIZE, OUTPUT_SIZE), interpolation=cv2.INTER_LINEAR)

        return np.ascontiguousarray(depth_res.astype(np.float32, copy=False))


def main():
    zed_camera = ZEDCamera()
    while True:
        left_img, right_img, depth = zed_camera.get_frames()
        combined_img = np.hstack((left_img, right_img))
        cv2.imshow("ZED Camera - Left and Right", combined_img[:, :, ::-1])

        # Depth visualization (debug)
        depth_vis = depth.copy()
        depth_vis[~np.isfinite(depth_vis)] = 0.0
        depth_vis = np.clip(depth_vis, 0.0, 2.0)
        depth_u8 = (depth_vis / 2.0 * 255.0).astype(np.uint8)
        cv2.imshow("ZED Depth (0-2m)", depth_u8)

        k = cv2.waitKey(50) & 0xFF
        if k == ord('q'):
            break
    zed_camera.zed.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
