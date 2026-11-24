"""Offline behaviour of pretrained-weight loading (audit M2)."""
import urllib.error

import pytest

from src.models import weights as W


def test_every_backbone_has_a_weights_file_name():
    for name in W.BACKBONES:
        assert W.weights_file(name).suffix == ".pth"


def test_clear_error_without_network(monkeypatch):
    def offline(weights=None):
        raise urllib.error.URLError("network unreachable")

    monkeypatch.setitem(W.BACKBONES, "resnet34", (offline, W.BACKBONES["resnet34"][1]))
    with pytest.raises(RuntimeError, match="fetch_weights.py"):
        W.build_backbone("resnet34", pretrained=True)


def test_no_download_when_not_pretrained(monkeypatch):
    calls = []

    def builder(weights=None):
        calls.append(weights)
        return "net"

    monkeypatch.setitem(W.BACKBONES, "resnet34", (builder, W.BACKBONES["resnet34"][1]))
    assert W.build_backbone("resnet34", pretrained=False) == "net"
    assert calls == [None]
