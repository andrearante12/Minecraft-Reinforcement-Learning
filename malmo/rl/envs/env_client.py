"""
envs/env_client.py
------------------
Generic environment client. Connects to env_server.py over a TCP socket
and exposes the same reset() / step() / close() interface as ParkourEnv.

No environment-specific knowledge lives here — the client just forwards
commands and receives observations as JSON. INPUT_SIZE is passed in from
the env's config so the training script knows the observation shape.

Usage:
    from envs.env_client import EnvClient
    from training.configs.simple_jump_cfg import SimpleJumpCFG as CFG

    env = EnvClient(CFG.INPUT_SIZE)
    obs = env.reset()
    obs, reward, done, info = env.step(action)
"""

import json
import socket
import struct
import base64
import numpy as np

HOST = "127.0.0.1"
PORT = 9999


class EnvClient:
    def __init__(self, input_size, host=HOST, port=PORT, video=False, frame_shape=(64, 64, 3)):
        """video=True switches reset()/step() to return (vec, frame) observation
        tuples instead of a flat vector — only for use with a VIDEO_ENABLED env
        (e.g. hunting_video) and algos/dreamer_video.py. Default False keeps
        every other caller (train.py, evaluate.py, utils/*, live_viz.py, ...)
        completely unaffected."""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((host, port))
        self.observation_shape = (input_size,)
        self.video = video
        self.frame_shape = frame_shape
        # Latest camera frame whenever the server ships one (video envs, or any
        # env under MALMO_RECORD_VIDEO=1) — read by the live split-screen viewer.
        self.last_frame = None
        print("Connected to env server at {0}:{1}".format(host, port))

    def _decode_frame(self, resp):
        shape = tuple(resp.get("frame_shape", self.frame_shape))
        if "frame_b64" not in resp:
            return np.zeros(shape, dtype=np.uint8)
        raw = base64.b64decode(resp["frame_b64"])
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()

    def _remember_frame(self, resp):
        """Decode this response's frame into self.last_frame; None if it has none."""
        if "frame_b64" not in resp:
            return None
        self.last_frame = self._decode_frame(resp)
        return self.last_frame

    def _send(self, data):
        msg = json.dumps(data).encode()
        self.sock.sendall(struct.pack(">I", len(msg)) + msg)

    def _recv(self):
        try:
            raw = self.sock.recv(4)
            if not raw:
                raise ConnectionError("Server closed the connection unexpectedly.")
            length = struct.unpack(">I", raw)[0]
            data   = b""
            while len(data) < length:
                chunk = self.sock.recv(length - len(data))
                if not chunk:
                    raise ConnectionError("Server disconnected mid-message.")
                data += chunk
            return json.loads(data.decode())
        except Exception as e:
            raise ConnectionError("recv failed: {0}".format(e))

    def reset(self, max_retries=5, force_reset=False):
        import time
        for attempt in range(max_retries):
            msg = {"cmd": "reset"}
            if force_reset:
                msg["force_reset"] = True
            self._send(msg)
            resp = self._recv()
            if "error" in resp:
                print("WARNING: reset failed (attempt {0}/{1}): {2}".format(
                    attempt + 1, max_retries, resp["error"]))
                if attempt == max_retries - 1:
                    raise RuntimeError("reset failed after {0} retries: {1}".format(
                        max_retries, resp["error"]))
                time.sleep(10)
                continue
            vec = np.array(resp["obs"], dtype=np.float32)
            frame = self._remember_frame(resp)
            if self.video:
                return vec, frame if frame is not None else self._decode_frame(resp)
            return vec

    def step(self, action):
        act = int(action) if np.ndim(action) == 0 else [float(v) for v in np.asarray(action).ravel()]
        self._send({"cmd": "step", "action": act})
        resp = self._recv()
        if "error" in resp:
            # Treat mission failure mid-episode as a terminal step
            print("WARNING: step failed (mission error), ending episode")
            dummy_vec = np.zeros(self.observation_shape, dtype=np.float32)
            dummy_info = {"outcome": "mission_error", "steps": 0, "pos": (0, 0, 0), "action": "none"}
            if self.video:
                dummy_obs = (dummy_vec, np.zeros(self.frame_shape, dtype=np.uint8))
            else:
                dummy_obs = dummy_vec
            return dummy_obs, -5.0, True, dummy_info
        vec = np.array(resp["obs"], dtype=np.float32)
        frame = self._remember_frame(resp)
        if self.video:
            obs = (vec, frame if frame is not None else self._decode_frame(resp))
        else:
            obs = vec
        return (
            obs,
            float(resp["reward"]),
            bool(resp["done"]),
            resp["info"],
        )

    def chat(self, commands):
        """Send chat/slash commands to the game (needs env_server --viz). Returns #sent."""
        self._send({"cmd": "chat", "commands": list(commands)})
        resp = self._recv()
        return int(resp.get("sent", 0))

    def switch_env(self, env_name):
        self._send({"cmd": "switch_env", "env": env_name})
        resp = self._recv()
        if "error" in resp:
            raise RuntimeError("switch_env failed: {0}".format(resp["error"]))
        return resp

    def close(self):
        self._send({"cmd": "close"})
        self.sock.close()
