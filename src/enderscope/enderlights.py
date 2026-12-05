import serial

from src.enderscope.serial import SerialDevice

class Enderlights(SerialDevice):
    """Illumination device built from an Arduino board and a NeoPixel RGB LED ring."""

    def __init__(
        self,
        port,
        baud_rate=9600,
        parity=serial.PARITY_NONE,
        stop_bits=serial.STOPBITS_ONE,
        byte_size=serial.EIGHTBITS,
    ):
        """Open the serial connection to the Arduino illuminator.

        Args:
            port: Serial port path or pyserial port object.
            baud_rate (int, optional): Baud rate. Defaults to 9600.
            parity: Parity setting. Defaults to ``serial.PARITY_NONE``.
            stop_bits: Stop-bit count. Defaults to ``serial.STOPBITS_ONE``.
            byte_size: Byte size. Defaults to ``serial.EIGHTBITS``.
        """
        super().__init__(port, baud_rate, parity, stop_bits, byte_size)

    def write_code(self, code, check_ok=True, debug=False):
        """Send a Marlin command to the Arduino and return the device response.

        The response is echoed to stdout when it does not start with ``ok`` so
        the caller can see non-acknowledged commands.

        Args:
            code (str): The Marlin command string to send.
            check_ok (bool, optional): Unused here; kept for API parity with
                ``SerialDevice.write_code``. Defaults to True.
            debug (bool, optional): Unused here; kept for API parity with
                ``SerialDevice.write_code``. Defaults to False.

        Returns:
            str: The decoded response line read from the serial port.
        """
        super().write_code(code)
        response = self.serial.readline().decode("utf-8")
        if not response.startswith("ok"):
            print(response.strip("\n"))
        return response

    def shutter(self, s):
        """Open or close a virtual shutter.

        Args:
            s (bool): True to open (light) the shutter, False to close it.
        """
        code = f"S0"
        if s == True:
            code = f"S1"
        self.write_code(code)

    def mode(self, value):
        """Switch the illumination mode.

        Args:
            value (int): Mode identifier.
        """
        code = f"M{value}"
        self.write_code(code)

    def parameter(self, value):
        """Set an illumination parameter.

        Args:
            value (int): Parameter identifier.
        """
        code = f"P{value}"
        self.write_code(code)

    def red(self, value):
        """Set the red channel level.

        Args:
            value (int): Red channel value.
        """
        code = f"R{value}"
        self.write_code(code)

    def green(self, value):
        """Set the green channel level.

        Args:
            value (int): Green channel value.
        """
        code = f"G{value}"
        self.write_code(code)

    def blue(self, value):
        """Set the blue channel level.

        Args:
            value (int): Blue channel value.
        """
        code = f"B{value}"
        self.write_code(code)

    def color(self, r, g, b):
        """Set the RGB levels of the ring.

        Args:
            r (int): Red channel value.
            g (int): Green channel value.
            b (int): Blue channel value.
        """
        self.red(r)
        self.green(g)
        self.blue(b)

    def reset(self):
        """Reset the illuminator to a blank, default state."""
        self.shutter(False)
        self.mode(0)
        self.write_code(f"MA65535\n")
        self.color(20, 20, 20)