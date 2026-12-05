from dataclasses import dataclass

@dataclass
class Bed:
    """Default kinematics and grid geometry of the Ender 3 print bed.

    Attributes:
        x_lim (tuple): Inclusive ``(min, max)`` extent of the bed along X.
        y_lim (tuple): Inclusive ``(min, max)`` extent of the bed along Y.
        z_lim (tuple): Inclusive ``(min, max)`` extent of the bed along Z.
        rest_height (int): Z height the camera retracts to when parked.
        individual_height (int): Z height offset used when imaging one disc.
        qr_start_x (int): X coordinate where the QR-code grid starts.
        qr_start_y (int): Y coordinate where the QR-code grid starts.
        row_count (int): Number of plate rows in the disc grid.
        col_count (int): Number of plate columns in the disc grid.
    """

    x_lim: tuple = (0, 235)
    y_lim: tuple = (0, 235)
    z_lim: tuple = (0, 235)

    rest_height: int = 100
    individual_height: int = 36

    qr_start_x = 15
    qr_start_y = 25

    row_count: int = 9
    col_count: int = 9

    @property
    def x_min(self):
        """Return the minimum X coordinate of the bed."""
        return self.x_lim[0]

    @property
    def x_max(self):
        """Return the maximum X coordinate of the bed."""
        return self.x_lim[1]

    @property
    def y_min(self):
        """Return the minimum Y coordinate of the bed."""
        return self.y_lim[0]

    @property
    def y_max(self):
        """Return the maximum Y coordinate of the bed."""
        return self.y_lim[1]

    @property
    def z_min(self):
        """Return the minimum Z coordinate of the bed."""
        return self.z_lim[0]

    @property
    def z_max(self):
        """Return the maximum Z coordinate of the bed."""
        return self.z_lim[1]


bed = Bed()