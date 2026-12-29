"""Live transferred navigation with Qwen 4 visual stop recognition."""
import hashlib
import json
import time
import struct
import math
import torch
import zipfile
from pathlib import Path

import numpy as np

from exit_vision import Vision
from navigation import Navigation

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assisted_assets'
# Guest identity used by the original dense release card.
GUEST_ID = '92176a5df273ec336bd03ce9fd7fd4011624438da2cf1b2b75f80d503419b4ab'

def identity():
    media=json.loads((ROOT/'components.json').read_text())['sha256']
    return dict(checkpoint=GUEST_ID,disk=media['disk.bin'],drom=media['drom.bin'])

def program_hash():
    return hashlib.sha256((ASSETS/'navigation-program.safetensors').read_bytes()).hexdigest()

def resume(path,read_card):
    with zipfile.ZipFile(path) as card:
        meta = json.loads(card.read('manifest.json'))
        if meta.get('identity') != identity():
            raise ValueError('Assisted mode needs a compatible saved navigator')
        nav = card.read('navigation.json')
        if hashlib.sha256(nav).hexdigest() != meta.get('navigation'):
            raise ValueError('Invalid saved navigator checksum')
        if 'format' in meta:
            if meta.get('mode')!='assisted' or meta.get('variant')!='compact' or meta.get('navigator_program')!=program_hash():
                raise ValueError('Incompatible assisted game card')
            _,record,_=read_card(path)
        else:
            data={k:card.read(k+'.bin') for k in ('ram','state')}
            for k,v in data.items():
                if hashlib.sha256(v).hexdigest()!=meta.get(k):
                    raise ValueError(f'Invalid saved {k}')
            if len(data['ram'])!=32768 or len(data['state'])!=136:
                raise ValueError('Invalid saved machine dimensions')
            record=dict(**data,frame=data['ram'][624:1392],console=b'',disk=b'')
    navigator=Navigation(ASSETS)
    navigator.resume(json.loads(nav))
    return record, navigator

def correct_pose(navigator, ram):
    # ABI of the compact release firmware: players[0].mo -> x, y, angle.
    pointer = struct.unpack_from('<I', ram, 1728)[0]
    x, y = (v / 65536 for v in struct.unpack_from('<ii', ram, pointer))
    estimated = navigator.net.xy.tolist()
    error = math.dist(estimated, (x, y))
    if error < 16:
        return None
    angle = struct.unpack_from('<I', ram, pointer + 24)[0] * (360 / 2**32)
    navigator.net.xy.copy_(torch.tensor([x, y], dtype=torch.float64))
    navigator.net.yaw.fill_(angle)
    return dict(estimated_xy=estimated, guest_xy=[x,y], guest_yaw=angle, error=error)

def recovery_turn(navigator, proposal):
    """Aim at a closer ordinary waypoint, preserving interaction and final approach."""
    guide = navigator.net
    index = int(guide.guide[0])
    if index >= len(guide.path) - 42 or proposal not in ('a','d','w'):
        return proposal
    dx, dy = (guide.path[index + 6] - guide.xy).tolist()
    bearing = math.degrees(math.atan2(dy, dx))
    error = (bearing - float(guide.yaw[0]) + 180) % 360 - 180
    if abs(error) <= 9:
        return 'w'
    return 'a' if error > 0 else 'd'

def drive(navigator, initial, palette, advance, log, budget, interrupted, guest_pose=False, close_waypoint=False):
    reference = np.load(ASSETS / 'intermission.npy')
    prototype = (ASSETS / 'intermission-reference.bin').read_bytes()
    vision = Vision()
    record = initial
    try:
        for turn in range(budget + 1):
            before = record['frame']
            if turn == 0 or (navigator.net.inspect_exit() and
                             sum(a != b for a,b in zip(before, prototype)) < len(before)//2):
                vector = vision.features(before,palette)
                distance = float(np.sum((vector-reference)**2))
                log('inspect', turn=turn, squared_distance=distance, threshold=1e-6)
                if distance < 1e-6:
                    return record, 'visual intermission', turn
            if interrupted():
                return record, 'operator interrupt', turn
            if turn == budget:
                return record, 'turn limit', turn
            start = time.perf_counter()
            correction = correct_pose(navigator, record['ram']) if guest_pose else None
            proposal = navigator.action(False)
            key = recovery_turn(navigator, proposal) if close_waypoint else proposal
            if key not in {'w','a','s','d','e','f','.'}:
                raise ValueError(f'Invalid navigator key {key!r}')
            record = advance(key)
            navigator.update(np.frombuffer(before,np.uint8), key, np.frombuffer(record['frame'],np.uint8))
            log('tick', turn=turn+1, source='transferred navigator', key=key,
                navigator_proposal=proposal, pose_correction=correction, before_frame=hashlib.sha256(before).hexdigest(),
                control_guest_update_seconds=time.perf_counter()-start)
    finally:
        vision.lib.stop_encoder(vision.handle)
