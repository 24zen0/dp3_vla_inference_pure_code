from ..controllers import common
from ..utils.timer import Timer
from ..utils import input_choice, input_typed, TrajectoryRecorder
from ..utils.cameras import CameraVisualizer
from ..cameras import MultiCamera

import pynput
from pynput import keyboard
import transforms3d as t3d
import controllers
import random
import zmq
import datetime
import numpy as np
import io
import PIL.Image
import termios
import sys
import time
import threading

class GraspMode:
    def __init__(self, args, only_grasp=True):
        self.args = args
        self.only_grasp = only_grasp

        self.multi_camera = MultiCamera(args.cameras)
        self.camera_visualizer = CameraVisualizer(self.multi_camera)

        self.blocking = self.args.controller == "blocking"
        self.robot_controller = controllers.FrankaROSController(
            "logical" if self.blocking else "physical",
            self.args.extended_finger
        )

        self.robot_lock = threading.RLock()
        self.env_id = random.randint(0, 1000000000)
        self._mirror_buffer = []
        self.robot_controller.set_log_sink(self._mirror_sink)

        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.connect(f"tcp://10.119.31.34:6661")
        self.socket.setsockopt(zmq.LINGER, 0)          # 关闭时别卡
        self.socket.setsockopt(zmq.SNDTIMEO, 3000)     # send 最多等 3s
        self.socket.setsockopt(zmq.RCVTIMEO, 3000)     # recv 最多等 3s
        self._log_step = 0

        # Action/state debug (always on, no env gating)
        self._action_debug = True
        self._action_debug_every = 1
        self._action_debug_counter = 0

    def run(self):
        # ===== DEBUG: ping server BEFORE moving robot =====
        try:
            import zmq, numpy as np

            context = zmq.Context.instance()
            sock = context.socket(zmq.REQ)
            sock.setsockopt(zmq.RCVTIMEO, 2000)   # 2s timeout
            sock.connect(f"tcp://10.119.31.34:6661")

            mock_image = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
            test_data = {
                "image_array": [mock_image],
                "image_wrist_array": [mock_image],
                "proprio_array": [np.zeros(7, dtype=np.float32) for _ in range(1)],
                "text": "main preflight ping",
            }
            sock.send_pyobj(test_data)
            resp = sock.recv_pyobj()
            self._mirror_log(f"[main] server ping ok, resp: {resp}")
            sock.close(0)
        except Exception as e:
            self._mirror_log(f"[main] server ping FAILED: {repr(e)}")
        # ===== END DEBUG =====
        self._mirror_log("didn't enter loop")

        while True:
            self._mirror_log("before goto_init")
            self._goto_init()
            self._mirror_log("after goto_init")
            self.robot_controller.reset_history()

            termios.tcflush(sys.stdin, termios.TCIOFLUSH)

            instruction = 'grasp'
            self._run_once(instruction)

    def _run_once(self, instruction):
        self._mirror_log("into _run_once")
        self.finished = False
        self.paused = False
        timer = Timer()
        folder = f'{self.args.save_to}-{datetime.datetime.now().strftime("%Y%m%d%H%M%S")}'
        recorder = TrajectoryRecorder(folder=folder)
        # self.camera_visualizer.set_caption(0, instruction)
        # self.camera_visualizer.start_recording(f'{folder}/video.mp4')

        with pynput.keyboard.Listener(on_press=self._on_keyboard_press, on_release=self._on_keyboard_release):
            while not self.finished:
                time.sleep(0.005)
                if self.paused or self.robot_controller.abnormal:
                    time.sleep(0.1)
                    continue

                with self.robot_lock:
                    if self.paused:
                        continue
                    step_info = {}

                    # if eef closed to 0, force open
                    if self.robot_controller.get_eef_width() < 0.0013:
                        eef_pose = self.robot_controller.get_eef_pose()
                        current_position = eef_pose[:3]
                        current_orientation = eef_pose[3:6]
                        current_orientation_mat = t3d.euler.euler2mat(*current_orientation)
                        try:
                            self.robot_controller.execute_waypoints([
                                ([*current_position[:2], max(0.30, current_position[2])], current_orientation_mat, 1)
                            ])
                        except RuntimeError:
                            continue
                        try:
                            self.robot_controller.wait_for_reach(common.POS_TOL, common.ROT_TOL, 3)
                        except (RuntimeError, TimeoutError):
                            continue
                        self.robot_controller.reset_history()
                        continue

                     # get camera frames
                    frames = self.multi_camera.get_frames()

                    # Supported:
                    # - old: [left_rgb, right_rgb] (len==2) -> send placeholder depth
                    # - new: [left_rgb, right_rgb, depth_f32] (len==3) -> send real depth
                    if len(frames) == 2:
                        left_rgb, right_rgb = frames
                        depth_f32 = np.array([[0.]], dtype=np.float32)  # compatibility
                    elif len(frames) == 3:
                        left_rgb, right_rgb, depth_f32 = frames
                        depth_f32 = np.asarray(depth_f32, dtype=np.float32)
                    else:
                        raise RuntimeError(
                            f"Unsupported camera frame count: {len(frames)} (expected 2 or 3). "
                            f"frames types={[type(x) for x in frames]}"
                        )

                    # compress depth as PNG of bitcast float32 -> uint8[H,W,4]
                    compressed_depth = self._compress_depth_f32_png(depth_f32)

                    prev_eef_pose = self.robot_controller.get_eef_pose(0.3)
                    eef_pose = self.robot_controller.get_eef_pose()
                    self._log_step += 1
                    step = self._log_step

                    img_wrist_bytes = self._compress_image(left_rgb)   # left camera
                    img_bytes = self._compress_image(right_rgb)        # right camera

                    # ----- state_controller_tx (before send) -----
                    dx, dy, dz, droll, dpitch, dyaw, grip = [float(x) for x in eef_pose.tolist()]
                    self._mirror_log(
                        "[state_controller_tx][delta_pos] "
                        f"dx={dx:+.6f}, dy={dy:+.6f}, dz={dz:+.6f} | "
                        f"[delta_orientation_rpy] droll={droll:+.6f}, dpitch={dpitch:+.6f}, dyaw={dyaw:+.6f} | "
                        f"[gripper] g={grip:+.3f} | env_id={self.env_id} step={step}"
                    )

                    message = {
                        "text": instruction,
                        # this order follows the data generation
                        "image_wrist_array": [img_wrist_bytes],
                        "image_array": [img_bytes],
                        "depth_array": [compressed_depth],  # <<< real depth now
                        "proprio_array": [prev_eef_pose, prev_eef_pose, prev_eef_pose, eef_pose],
                        "env_id": self.env_id,
                        "traj_metadata": None,
                        "compressed": True,
                        # 强烈建议带上，方便服务端区分编码
                        "depth_encoding": "png_bitcast_f32",
                    }
                    mirror_lines = self._drain_mirror_logs()
                    if mirror_lines:
                        message["client_log_lines"] = mirror_lines

                    # ---------------------- DEBUG (send-side) ----------------------
                    # 只在你排错时开，确认稳定后删掉这段。
                    import io
                    from PIL import Image

                    def _is_png_bytes(b):
                        return isinstance(b, (bytes, bytearray)) and len(b) >= 8 and b[:8] == b"\x89PNG\r\n\x1a\n"

                    def _dbg_decode_depth_png(depth_png: bytes):
                        # decode png -> (H,W,4) uint8
                        arr_u8 = np.array(Image.open(io.BytesIO(depth_png)))
                        # expect HxWx4
                        if arr_u8.ndim != 3 or arr_u8.shape[2] != 4 or arr_u8.dtype != np.uint8:
                            self._mirror_log(f"[tx][depth] decoded unexpected: {arr_u8.shape} {arr_u8.dtype}")
                            return
                        d = arr_u8.view(np.float32).reshape(arr_u8.shape[0], arr_u8.shape[1])
                        valid = np.isfinite(d) & (d > 0)
                        if valid.any():
                            self._mirror_log(
                                f"[tx][depth] shape {d.shape} "
                                f"valid_ratio {float(valid.mean())} "
                                f"min {float(d[valid].min())} "
                                f"max {float(d[valid].max())}"
                            )
                        else:
                            self._mirror_log(f"[tx][depth] shape {d.shape} valid_ratio 0.0 min/max=None")

                    # types + png magic
                    self._mirror_log(f"[tx] img types: {type(img_bytes)} {type(img_wrist_bytes)} {type(compressed_depth)}")
                    self._mirror_log(
                        f"[tx] png magic: "
                        f"{_is_png_bytes(img_bytes)} "
                        f"{_is_png_bytes(img_wrist_bytes)} "
                        f"{_is_png_bytes(compressed_depth)}"
                    )

                    # sanity decode depth and print stats
                    try:
                        _dbg_decode_depth_png(compressed_depth)
                    except Exception as e:
                        self._mirror_log(f"[tx][depth] decode failed: {repr(e)}")
                    # -------------------- DEBUG end --------------------

                    self._mirror_log("before timer request")
                    
                    # ---------------------- DEBUG (send-side) ----------------------

                    with timer("request"):
                        try:
                            t0 = time.time()
                            self._mirror_log(f"[request] sending... keys= {sorted(message.keys())}")
                            self.socket.send_pyobj(message)
                            self._mirror_log(f"[request] sent in {time.time()-t0:.3f}s, waiting reply...")

                            t1 = time.time()
                            response = self.socket.recv_pyobj()
                            keys = sorted(response.keys()) if isinstance(response, dict) else type(response)
                            self._mirror_log(f"[request] got reply in {time.time()-t1:.3f}s, keys= {keys}")

                        except zmq.Again:
                            self._mirror_log(
                                "[request] TIMEOUT waiting for server reply (or send timeout). "
                                "Check: server process alive? correct ip/port? server stuck/not replying?"
                            )
                            raise
                    # -------------------- DEBUG end --------------------

                    
                    self._mirror_log("after timer request")

                    self._mirror_log(f"policy: request time {timer.get_time('request'):.2f}s")

                    step_info.update({
                        "request": message,
                        "response": response,
                        "request_delay": timer.get_time("request"),
                        "qpos": self.robot_controller.get_qpos(),
                    })

                    assert response["info"] == "success", "invalid response from server"
                    debug = response["debug"]
                    if "pose" in debug:
                        self.robot_controller.update_tf('grasp_pose', debug["pose"][0], debug["pose"][1])
                    if "proprio" in debug:
                        self.robot_controller.update_tf('proprio', debug["proprio"][0], debug["proprio"][1])
                        self.robot_controller.update_tf('proprio_gt', debug["proprio_gt"][0], debug["proprio_gt"][1])
                    if debug.get("bbox") is not None:
                        # the order matches simulation
                        self.camera_visualizer.set_bbox(0, (debug["bbox"][0], (224, 224)))
                        self.camera_visualizer.set_bbox(1, (debug["bbox"][1], (224, 224)))

                    delta_actions = response["result"]
                    act_rows = delta_actions if getattr(delta_actions, "ndim", 1) > 1 else [delta_actions]
                    for sub_idx, action in enumerate(act_rows):
                        dx, dy, dz, droll, dpitch, dyaw, grip = [float(x) for x in action.tolist()]
                        self._mirror_log(
                            "[action_controller_rx][delta_pos] "
                            f"dx={dx:+.6f}, dy={dy:+.6f}, dz={dz:+.6f} | "
                            f"[delta_orientation_rpy] droll={droll:+.6f}, dpitch={dpitch:+.6f}, dyaw={dyaw:+.6f} | "
                            f"[gripper] g={grip:+.3f} | env_id={self.env_id} step={step} substep={sub_idx}"
                        )
                    self._action_debug_counter += 1

                    current_position = eef_pose[:3]
                    current_orientation_mat = t3d.euler.euler2mat(*eef_pose[3:6])
                    abs_actions = []
                    cnt = 0

                    if self._action_debug and (self._action_debug_counter % max(1, self._action_debug_every) == 0):
                        ee0 = eef_pose
                        self._mirror_log(
                            "[rx][state] "
                            f"eef_xyz=({ee0[0]:+.4f},{ee0[1]:+.4f},{ee0[2]:+.4f}) "
                            f"eef_rpy(rad)=({ee0[3]:+.4f},{ee0[4]:+.4f},{ee0[5]:+.4f}) "
                            f"grip={ee0[6]:+.1f}"
                        )

                    for action in delta_actions:
                        assert action[6] in [-1., 1., 0.], "please quantize gripper actions before passing it to me"
                        if self._action_debug and (self._action_debug_counter % max(1, self._action_debug_every) == 0):
                            dx, dy, dz, dr, dp, dyaw, g = [float(x) for x in action.tolist()]
                            self._mirror_log(
                                "[rx][delta_cmd] "
                                f"step={cnt} dp=({dx:+.4f},{dy:+.4f},{dz:+.4f}) "
                                f"drpy(rad)=({dr:+.4f},{dp:+.4f},{dyaw:+.4f}) "
                                f"grip={g:+.1f}"
                            )
                        target_position = current_position + action[:3]
                        target_orientation_mat = t3d.euler.euler2mat(*action[3:6]) @ current_orientation_mat
                        abs_actions.append((target_position, target_orientation_mat, action[6]))
                        self.robot_controller.update_tf('target_' + str(cnt), abs_actions[cnt][0], t3d.euler.mat2euler(abs_actions[cnt][1]))
                        cnt = cnt + 1
                        current_position = target_position
                        current_orientation_mat = target_orientation_mat

                    step_info["actions"] = abs_actions
                    try:
                        self._mirror_log(f"[control] {len(abs_actions)} actions returned; waiting for your Enter before each step...")
                        self.robot_controller.execute_waypoints(abs_actions)
                    except RuntimeError:
                        continue

                    # ----- state_controller_tx_after (post execution) -----
                    eef_after = self.robot_controller.get_eef_pose()
                    dx, dy, dz, droll, dpitch, dyaw, grip = [float(x) for x in eef_after.tolist()]
                    self._mirror_log(
                        "[state_controller_tx_after][delta_pos] "
                        f"dx={dx:+.6f}, dy={dy:+.6f}, dz={dz:+.6f} | "
                        f"[delta_orientation_rpy] droll={droll:+.6f}, dpitch={dpitch:+.6f}, dyaw={dyaw:+.6f} | "
                        f"[gripper] g={grip:+.3f} | env_id={self.env_id} step={step}"
                    )

                    # After executing, sample actual pose and print end error vs last target (best-effort).
                    if self._action_debug and (self._action_debug_counter % max(1, self._action_debug_every) == 0) and len(abs_actions) > 0:
                        try:
                            eef_after = self.robot_controller.get_eef_pose()
                            last_target_pos, last_target_R, last_target_g = abs_actions[-1]
                            last_target_rpy = t3d.euler.mat2euler(last_target_R)
                            pos_err = np.linalg.norm(np.asarray(last_target_pos) - np.asarray(eef_after[:3]))
                            self._mirror_log(
                                "[rx][state_after] "
                                f"eef_xyz=({eef_after[0]:+.4f},{eef_after[1]:+.4f},{eef_after[2]:+.4f}) "
                                f"eef_rpy(rad)=({eef_after[3]:+.4f},{eef_after[4]:+.4f},{eef_after[5]:+.4f}) "
                                f"grip={eef_after[6]:+.1f}"
                            )
                            self._mirror_log(
                                "[rx][target_last] "
                                f"xyz=({float(last_target_pos[0]):+.4f},{float(last_target_pos[1]):+.4f},{float(last_target_pos[2]):+.4f}) "
                                f"rpy(rad)=({float(last_target_rpy[0]):+.4f},{float(last_target_rpy[1]):+.4f},{float(last_target_rpy[2]):+.4f}) "
                                f"grip={float(last_target_g):+.1f} | pos_err={pos_err:.4f}m"
                            )
                        except Exception as e:
                            self._mirror_log(f"[rx][state_after] failed to read pose: {repr(e)}")

                    recorder.submit_step(step_info)

        self.camera_visualizer.stop_recording()
        self.camera_visualizer.clear()
        recorder.finish()

        # put down
        eef_pose = self.robot_controller.get_eef_pose()
        current_position = eef_pose[:3]
        current_orientation_mat = t3d.euler.euler2mat(*eef_pose[3:6])
        # release the object and lift
        self.robot_controller.execute_waypoints([([*current_position[:2], current_position[2]], current_orientation_mat, 0)])

    def _compress_depth_f32_png(self, depth_f32: np.ndarray) -> bytes:
        """
        Encode float32 depth (H,W) into PNG bytes by bitcasting float32 -> uint8[4] per pixel.
        This matches the original "compatibility" encoding, but now with real depth.
        """
        d = np.asarray(depth_f32, dtype=np.float32)
        if d.ndim != 2:
            # accept (H,W,1)
            if d.ndim == 3 and d.shape[2] == 1:
                d = d[:, :, 0]
            else:
                raise ValueError(f"depth must be (H,W) float32. got shape={d.shape}, dtype={d.dtype}")

        d = np.ascontiguousarray(d, dtype=np.float32)
        h, w = d.shape
        d_u8 = d.view(np.uint8).reshape(h, w, 4)  # float32 raw bytes

        bytes_io = io.BytesIO()
        PIL.Image.fromarray(d_u8).save(bytes_io, format="PNG", compress_level=9)
        return bytes_io.getvalue()

    def _mirror_log(self, msg: str):
        print(msg)
        self._mirror_buffer.append(msg)

    def _mirror_sink(self, msg: str):
        self._mirror_buffer.append(msg)

    def _drain_mirror_logs(self):
        lines = self._mirror_buffer
        self._mirror_buffer = []
        return lines

    def _on_keyboard_press(self, key):
        if hasattr(key, "char"):
            # open gripper
            if key.char == '=':
                self._mirror_log('keyboard: force open gripper...')
                with self.robot_lock:
                    self.paused = True
                    self.robot_controller.move_gripper('open')
                    self._mirror_log('keyboard: gripper opened, and paused')
            # close gripper
            elif key.char == '-':
                self._mirror_log('keyboard: force close gripper...')
                with self.robot_lock:
                    self.paused = True
                    self.robot_controller.move_gripper('close')
                    self._mirror_log('keyboard: gripper closed, and paused')
            # pause/resume
            elif key.char == 'p':
                self._mirror_log('keyboard: ' + ('pause...' if not self.paused else 'resume...'))
                with self.robot_lock:
                    self.paused = not self.paused
                    self._mirror_log('keyboard : ' + ('paused' if self.paused else 'resumed'))
            # quit
            elif key.char == 'q':
                self._mirror_log('keyboard: finish trajectory')
                self.finished = True
            elif key.char == 'o':
                self._mirror_log('keyboard: place object...')
                with self.robot_lock:
                    self.paused = True
                    self._place_object()
                self._mirror_log('keyboard: finished placing, you can resume (p) or finish (q)')
            else:
                pass
        else:
            if key == keyboard.Key.space:
                with self.robot_lock:
                    self.paused = not self.paused
                self._mirror_log('keyboard: ' + ('pause' if self.paused else 'resume'))
            elif key == keyboard.Key.esc:
                exit(1)

    def _on_keyboard_release(self, key):
        import sys
        if hasattr(key, "char") or key in [keyboard.Key.space]:
            sys.stdout.write('\b \b')
            sys.stdout.flush()

    def _place_object(self):
        eef_pose = self.robot_controller.get_eef_pose()

        # lift to 0.5
        waypoint = ((eef_pose[0], eef_pose[1], 0.5), t3d.euler.euler2mat(-np.pi, 0., np.pi/4), -1)
        self.robot_controller.execute_waypoints([waypoint])

        # go to left point
        waypoint = ((0.20, 0.40, 0.5), t3d.euler.euler2mat(-np.pi, 0., np.pi/2), -1)
        self.robot_controller.execute_waypoints([waypoint])

        # go down, release object
        waypoint = ((0.20, 0.40, 0.20), t3d.euler.euler2mat(-np.pi, 0., np.pi/2), 1)
        self.robot_controller.execute_waypoints([waypoint])

        # go up
        waypoint = ((0.20, 0.40, 0.5), t3d.euler.euler2mat(-np.pi, 0., np.pi/2), 1)
        self.robot_controller.execute_waypoints([waypoint])

        # reset
        self._goto_init()

    def _goto_init(self):
        self._mirror_log("in goto_init")
        self.robot_controller.move_gripper('open')
        self._mirror_log("after move_gripper")
        init_pos = [0.36307235, -0.00142398, 0.48912046]
        init_ori_mat = t3d.euler.euler2mat(-np.pi, 0., np.pi/4)
        self.robot_controller.execute_waypoints([(init_pos, init_ori_mat, 1)])
        self._mirror_log("before wait_for_reach")
        self.robot_controller.wait_for_reach(common.POS_TOL, common.ROT_TOL, 5)
        self._mirror_log("after wait_for_reach")

    def _compress_image(self, image):
        bytes_io = io.BytesIO()
        PIL.Image.fromarray(image).save(bytes_io, format="JPEG")
        return bytes_io.getvalue()

