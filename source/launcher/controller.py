"""Qwen 4 screenshot inspection and native game control."""
import base64
import copy
import json
from pathlib import Path
import httpx

def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")

def infer(request, folder, name):
    save(folder / f"{name}-request.json", request)
    wire = copy.deepcopy(request)
    for msg in wire["messages"]:
        if isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if part["type"] == "image_url":
                    image = folder / part["image_url"]["url"]
                    part["image_url"]["url"] = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
    response = httpx.post("http://127.0.0.1:18442/v1/chat/completions", json=wire, timeout=600)
    response.raise_for_status()
    data = response.json()
    data["model"] = Path(data["model"]).name
    save(folder / f"{name}-response.json", data)
    return data["choices"][0]["message"]
