"""黑水基地分层底图：登记完整、能自定位，并且不会抢走已有地图的定位结果。

全部底图一起搜索只发生在录制、试跑和定位工具锁定地图之前；正式运行只加载所选地图。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_DIR = Path(__file__).resolve().parents[1]
MATERIALS = REPO_DIR / 'docs/materials'
MINIMAP_RECT = (1533, 206, 1734, 407)
BLACKWATER_LAYERS = {
    '能源层1', '能源层2', '能源层3', '能源层4', '实验层1', '实验层2', '实验层3', '阿塔庄园1', '阿塔庄园2',
}


@pytest.fixture(scope='module')
def all_locators() -> list:
    """一次加载全部底图，供本文件各用例共用。"""
    from bagel.vision.map_locator import load_map_locators

    return load_map_locators()


def test_blackwater_registered_but_not_selectable() -> None:
    """九层都登记在黑水基地下；地图尚未实机验证，所以不在可选地图里。"""
    from bagel.defs import MAP_BLACKWATER, MAPS
    from bagel.vision.map_locator import load_map_locators

    layers = load_map_locators(map_id=MAP_BLACKWATER)
    assert {layer.name.split('/', 1)[1] for layer in layers} == BLACKWATER_LAYERS
    assert MAP_BLACKWATER not in MAPS


def test_blackwater_layers_locate_themselves(all_locators: list) -> None:
    """从每层取一个底图窗口，在全部底图里搜索，应回到同一层、同一位置。"""
    from bagel.defs import MAP_BLACKWATER
    from bagel.vision.map_locator import MultiMapLocator

    for locator in all_locators:
        if locator.map_id != MAP_BLACKWATER:
            continue
        image = np.array(Image.open(locator.image_path).convert('RGBA'))
        ys, xs = np.where(image[:, :, 3] > 0)
        index = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
        x, y = int(xs[index]), int(ys[index])
        padded = np.pad(image[:, :, :3], ((100, 100), (100, 100), (0, 0)))
        window = np.ascontiguousarray(padded[y:y + 201, x:x + 201])
        hit = MultiMapLocator(all_locators).locate(window)
        assert hit is not None, locator.name
        layer, _, center = hit
        expected = (locator.origin[0] + x, locator.origin[1] + y)
        assert layer.name == locator.name
        assert math.dist(center, expected) <= 2, (locator.name, center, expected)


def _real_minimaps() -> list[tuple[str, np.ndarray]]:
    """已归档的雅努斯出生画面与城郊仓储二层入口段的小地图。"""
    frames = []
    for path in sorted((MATERIALS / 'spawn_points').glob('*_hud.webp')):
        left, top, right, bottom = MINIMAP_RECT
        frames.append((path.name, np.array(Image.open(path).convert('RGB'))[top:bottom, left:right]))
    for path in sorted((MATERIALS / 'minimap_heading').glob('poster_*.webp')):
        frames.append((path.name, np.array(Image.open(path).convert('RGB'))))
    return frames


def test_existing_maps_not_located_to_blackwater(all_locators: list) -> None:
    """已有地图的真实小地图，在加入黑水基地后仍定位到原地图。"""
    from bagel.defs import MAP_JANUS, MAP_OUTSKIRTS
    from bagel.vision.map_locator import MultiMapLocator

    frames = _real_minimaps()
    assert len(frames) >= 10
    for name, rgb in frames:
        hit = MultiMapLocator(all_locators).locate(rgb)
        assert hit is not None, name
        expected = MAP_JANUS if name.endswith('_hud.webp') else MAP_OUTSKIRTS
        assert hit[0].map_id == expected, (name, hit[0].name)
