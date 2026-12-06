"""Class definitions shared by the DeepLabV3+ inference model."""

NUM_CLASSES = 6  # background + five defect types

CLASS_NAMES = {
    0: "background",
    1: "erosion",
    2: "crack",
    3: "dirt",
    4: "scar",
    5: "wrinkle",
}

# Class ID -> display color (RGB).
CLASS_COLORS = {
    0: (0, 0, 0),
    1: (44, 29, 223),
    2: (165, 236, 223),
    3: (0, 224, 192),
    4: (230, 214, 73),
    5: (3, 94, 147),
}
