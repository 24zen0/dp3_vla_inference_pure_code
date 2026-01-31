#!/usr/bin/env python3
"""
Simple Server Validation (Depth + dummy image bytes, PIL-safe)

Protocol:
- compressed=True -> image_array/image_wrist_array/depth_array must be IMAGE FILE BYTES.
- depth_array bytes store float32 meters losslessly using:
    depth_f32 (H,W) -> view uint8 -> reshape (H,W,4) -> PNG bytes
IMPORTANT:
- Use PIL for PNG encoding to avoid channel-order issues (cv2 BGRA vs PIL RGBA).
"""

import zmq
import numpy as np
import argparse
import io
from PIL import Image


def encode_dummy_png_bytes() -> bytes:
    """
    Minimal 1x1 RGB PNG bytes for compatibility when server requires image keys.
    """
    img = np.zeros((1, 1, 3), dtype=np.uint8)
    bio = io.BytesIO()
    Image.fromarray(img, mode="RGB").save(bio, format="PNG", compress_level=9)
    return bio.getvalue()


def encode_depth_f32_as_png_bytes(depth_m: np.ndarray) -> bytes:
    """
    Encode float32 depth (H,W) meters into PNG bytes by bitcasting float32 -> uint8[4].
    The PNG decodes to (H,W,4) uint8; receiver should do:
        depth = depth_u8.view(np.float32).reshape(H,W)
    Use PIL to ensure channel order is preserved.
    """
    if depth_m.ndim != 2:
        raise ValueError(f"depth_m must be (H,W), got shape={depth_m.shape}")

    depth_f32 = np.ascontiguousarray(depth_m.astype(np.float32, copy=False))
    h, w = depth_f32.shape

    # bitcast float32 -> raw bytes -> (H,W,4)
    depth_u8 = depth_f32.view(np.uint8).reshape(h, w, 4)

    bio = io.BytesIO()
    # PIL will treat (H,W,4) uint8 as RGBA-like 4-channel image; crucially it preserves bytes order.
    Image.fromarray(depth_u8).save(bio, format="PNG", compress_level=9)
    return bio.getvalue()


def validate_server(server_ip: str, port: int, timeout: int, H: int = 256, W: int = 256) -> bool:
    """
    Validate server responds with a dict.

    Sends:
      - image_array:       [dummy_png_bytes]
      - image_wrist_array: [dummy_png_bytes]
      - depth_array:       [depth_png_bytes] (bitcast float32 meters)
      - proprio_array:     list of 4 arrays (float32)
      - text:              str
      - compressed:        True
      - depth_encoding:    "png_bitcast_f32"
    """
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.RCVTIMEO, timeout * 1000)

    try:
        socket.connect(f"tcp://{server_ip}:{port}")

        dummy_png = encode_dummy_png_bytes()

        # mock depth (meters, float32) in a sane range
        depth = np.random.uniform(0.2, 2.0, size=(H, W)).astype(np.float32)
        # sprinkle invalids similar to real sensors
        depth.flat[::997] = np.nan
        depth.flat[::1999] = np.inf
        depth.flat[::1234] = 0.0

        depth_png = encode_depth_f32_as_png_bytes(depth)

        mock_proprio = [np.random.randn(7).astype(np.float32) for _ in range(4)]

        test_data = {
            "compressed": True,

            # must be image BYTES when compressed=True
            "image_array": [dummy_png],
            "image_wrist_array": [dummy_png],
            "depth_array": [depth_png],

            "depth_encoding": "png_bitcast_f32",
            "proprio_array": mock_proprio,
            "text": "Validation test instruction (depth + dummy image bytes, PIL-safe)",
        }

        socket.send_pyobj(test_data)
        print(f"[validate] connected to tcp://{server_ip}:{port}")
        print("[validate] sent test_data keys:", sorted(test_data.keys()))

        response = socket.recv_pyobj()
        print("[validate] received response type:", type(response))
        if isinstance(response, dict):
            print("[validate] response keys:", sorted(response.keys()))
            print("[validate] response preview:", response)  # 你要看 ack 内容就看这行

        # Check if response is a valid dict
        if not isinstance(response, dict):
            print(f"✗ Server returned {type(response)}, expected dict")
            return False

        print(f"✓ Server at {server_ip}:{port} returned valid dict")
        return True


    except zmq.Again:
        print(f"✗ Server at {server_ip}:{port} timeout after {timeout}s")
        return False
    except Exception as e:
        print(f"✗ Error connecting to server at {server_ip}:{port}: {e}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate that the model server is running and returns a valid response (depth + dummy image bytes, PIL-safe)."
    )
    parser.add_argument("--ip", type=str, required=True, help="Server IP")
    parser.add_argument("--port", type=int, required=True, help="Server port")
    parser.add_argument("--timeout", type=int, default=5, help="Timeout in seconds (default: 5)")
    parser.add_argument("--H", type=int, default=256, help="Depth height (default: 256)")
    parser.add_argument("--W", type=int, default=256, help="Depth width (default: 256)")

    args = parser.parse_args()
    validate_server(args.ip, args.port, args.timeout, args.H, args.W)
