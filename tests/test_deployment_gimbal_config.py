from __future__ import annotations

from pathlib import Path

import yaml

from common.gimbal.mks_servo42_rs485 import DEFAULT_BAUDRATE
from tools.serial_io_service import _parse_args


ROOT = Path(__file__).resolve().parents[1]


def test_qualified_ch341_serial_settings_are_consistent(monkeypatch) -> None:
    control = yaml.safe_load((ROOT / "configs/base/gimbal.yaml").read_text(encoding="utf-8"))
    gimbal = control["gimbal"]

    monkeypatch.setattr("sys.argv", ["serial_io_service"])
    args = _parse_args()
    assert args.port == "/dev/ttyCH341USB0"
    assert args.baud == 115_200  # drivers set to 115200 (8AH 06) on 2026-11-22
    assert gimbal["encoder_imu_horizon_enabled"] is False
    assert DEFAULT_BAUDRATE == 115_200


def test_motor_parameter_template_preserves_qualified_baud() -> None:
    parameter_map = yaml.safe_load(
        (ROOT / "configs/bench/mks_parameters.yaml").read_text(encoding="utf-8")
    )["motors"]

    for address in (1, 2, 3):
        parameters = parameter_map[address]["parameters"]
        assert parameters[10] == 0x06  # Byte14: 115,200-baud UART selector (since 2026-11-22).
        assert parameters[11] == address  # Byte15: motor address.
