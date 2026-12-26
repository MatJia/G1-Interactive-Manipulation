"""12. 通过本地文件把仿真相机画面交给当前对话，等待一次技能选择。"""
import argparse
import json
import time
import uuid
from pathlib import Path
from threading import Event

from .agent import validate

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "chat"


def publish(path, data):
    """先写完临时文件，再一次性发布，避免读到半个 JSON。"""
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class ChatPlanner:
    mode = "chat"

    def __init__(self, folder=ROOT, timeout=300):
        self.folder = folder
        self.timeout = timeout
        self.cancelled = Event()

    def __call__(self, task, rgb, feedback):
        from PIL import Image
        return self.exchange(task, Image.fromarray(rgb), feedback)

    def exchange(self, task, image, feedback):
        token = uuid.uuid4().hex
        folder = self.folder / token
        folder.mkdir(parents=True)
        image.save(folder / "frame.png")
        request = folder / "request.json"
        reply = folder / "reply.json"
        pending = dict(id=token, task=task, feedback=feedback, expires=time.time() + self.timeout)
        deadline = time.monotonic() + self.timeout
        publish(request, pending)
        print(f"CHAT waiting {token}  {folder}", flush=True)
        try:
            while not self.cancelled.wait(0.15):
                if time.monotonic() >= deadline:
                    raise TimeoutError("chat reply timed out")
                if reply.exists():
                    data = json.loads(reply.read_text(encoding="utf-8"))
                    if not isinstance(data, dict) or data.get("id") != token:
                        raise ValueError("chat reply ID mismatch")
                    return validate(data.get("action"))
            raise RuntimeError("chat cancelled")
        finally:
            request.replace(folder / "closed.json")


def reply_to(token, action, root=ROOT):
    """给指定帧回复，拒绝过期、重复、无效或跨目录的请求。"""
    if uuid.UUID(hex=token).hex != token:
        raise ValueError("invalid frame ID")
    folder = root / token
    request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    if request["id"] != token or time.time() >= request["expires"]:
        raise ValueError("expired or mismatched frame")
    payload = dict(id=token, action=validate(action))
    # 只允许一个回复者发布动作。
    (folder / "claimed").touch(exist_ok=False)
    publish(folder / "reply.json", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="List pending frames or reply to one frame")
    parser.add_argument("frame", nargs="?")
    parser.add_argument("skill", nargs="?", choices=["observe", "reach_object", "done", "stop"])
    parser.add_argument("target", nargs="?")
    args = parser.parse_args()
    if not args.frame:
        for path in ROOT.glob("*/request.json"):
            try:
                req = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            if time.time() < req["expires"] and not (path.parent / "claimed").exists():
                print(json.dumps(req, ensure_ascii=False))
    else:
        action = {"skill": args.skill}
        if args.target:
            action["target"] = args.target
        try:
            reply_to(args.frame, action)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
