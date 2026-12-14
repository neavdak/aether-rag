from dataclasses import dataclass
import struct


@dataclass
class TelemetryFrame:
    seq: int
    battery_mv: int
    altitude_cm: int
    ekf_flags: int


class TelemetryParser:
    """Decodes compact 10-byte binary UART telemetry packets from the flight controller."""

    HEADER = 0xA55A

    @staticmethod
    def parse_frame(payload: bytes) -> TelemetryFrame:
        if len(payload) != 10:
            raise ValueError(f"Expected 10-byte telemetry frame, got {len(payload)}")
        header, seq, battery_mv, altitude_cm, ekf_flags = struct.unpack("<HHHhH", payload)
        if header != TelemetryParser.HEADER:
            raise ValueError(f"Invalid telemetry sync header: 0x{header:04x}")
        return TelemetryFrame(
            seq=seq,
            battery_mv=battery_mv,
            altitude_cm=altitude_cm,
            ekf_flags=ekf_flags,
        )
