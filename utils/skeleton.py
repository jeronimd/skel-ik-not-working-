class Skeleton:
    ROOT_BONE = "pelvis"

    # BONE_IDX = {
    #     # Core body
    #     "pelvis": 0,
    #     "spine001": 1,
    #     "spine002": 2,
    #     "spine003": 3,
    #     "neck": 4,
    #     "head": 5,
    #     "head_end": 6,

    #     # Left arm chain
    #     "shoulder_l": 7,
    #     "upperarm_l": 8,
    #     "forearm_l": 9,
    #     "hand_l": 10,

    #     # Left hand fingers
    #     "index01_l": 11,
    #     "index02_l": 12,
    #     "index03_l": 13,
    #     "index_end_l": 14,

    #     "middle01_l": 15,
    #     "middle02_l": 16,
    #     "middle03_l": 17,
    #     "middle_end_l": 18,

    #     "ring01_l": 19,
    #     "ring02_l": 20,
    #     "ring03_l": 21,
    #     "ring_end_l": 22,

    #     "pinky01_l": 23,
    #     "pinky02_l": 24,
    #     "pinky03_l": 25,
    #     "pinky_end_l": 26,

    #     "thumb01_l": 27,
    #     "thumb02_l": 28,
    #     "thumb03_l": 29,
    #     "thumb_end_l": 30,

    #     # Right arm chain
    #     "shoulder_r": 31,
    #     "upperarm_r": 32,
    #     "forearm_r": 33,
    #     "hand_r": 34,

    #     # Right hand fingers
    #     "index01_r": 35,
    #     "index02_r": 36,
    #     "index03_r": 37,
    #     "index_end_r": 38,

    #     "middle01_r": 39,
    #     "middle02_r": 40,
    #     "middle03_r": 41,
    #     "middle_end_r": 42,

    #     "ring01_r": 43,
    #     "ring02_r": 44,
    #     "ring03_r": 45,
    #     "ring_end_r": 46,

    #     "pinky01_r": 47,
    #     "pinky02_r": 48,
    #     "pinky03_r": 49,
    #     "pinky_end_r": 50,

    #     "thumb01_r": 51,
    #     "thumb02_r": 52,
    #     "thumb03_r": 53,
    #     "thumb_end_r": 54,

    #     # Left leg chain
    #     "upperleg_l": 55,
    #     "lowerleg_l": 56,
    #     "foot_l": 57,
    #     "toe_l": 58,
    #     "toe_end_l": 59,

    #     # Right leg chain
    #     "upperleg_r": 60,
    #     "lowerleg_r": 61,
    #     "foot_r": 62,
    #     "toe_r": 63,
    #     "toe_end_r": 64
    # }

    BONE_IDX = {
        # Core body
        "pelvis": 0,
        "spine001": 1,
        "spine002": 2,
        "spine003": 3,
        "neck": 4,
        "head": 5,
        "head_end": 6,

        # Left arm chain
        "shoulder_l": 7,
        "upperarm_l": 8,
        "forearm_l": 9,
        "hand_l": 10,

        # Right arm chain
        "shoulder_r": 11,
        "upperarm_r": 12,
        "forearm_r": 13,
        "hand_r": 14,

        # Left leg chain
        "upperleg_l": 15,
        "lowerleg_l": 16,
        "foot_l": 17,
        "toe_l": 18,
        "toe_end_l": 19,

        # Right leg chain
        "upperleg_r": 20,
        "lowerleg_r": 21,
        "foot_r": 22,
        "toe_r": 23,
        "toe_end_r": 24
    }

    BONES_BODY = [
        'pelvis', 'spine001', 'spine002', 'spine003',
        'neck', 'head', "head_end",
        'shoulder_l', 'upperarm_l', 'forearm_l', 'hand_l',
        'shoulder_r', 'upperarm_r', 'forearm_r', 'hand_r',
        'upperleg_l', 'lowerleg_l', 'foot_l', 'toe_l', "toe_end_l",
        'upperleg_r', 'lowerleg_r', 'foot_r', 'toe_r', "toe_end_r"
    ]

    BONES_HAND_LEFT = [
        "thumb01_l", "thumb02_l", "thumb03_l", "thumb_end_l",
        "index01_l", "index02_l", "index03_l", "index_end_l",
        "middle01_l", "middle02_l", "middle03_l", "middle_end_l",
        "ring01_l", "ring02_l", "ring03_l", "ring_end_l",
        "pinky01_l", "pinky02_l", "pinky03_l", "pinky_end_l"
    ]

    BONES_HAND_RIGHT = [
        "thumb01_r", "thumb02_r", "thumb03_r", "thumb_end_r",
        "index01_r", "index02_r", "index03_r", "index_end_r",
        "middle01_r", "middle02_r", "middle03_r", "middle_end_r",
        "ring01_r", "ring02_r", "ring03_r", "ring_end_r",
        "pinky01_r", "pinky02_r", "pinky03_r", "pinky_end_r"
    ]

    BONE_PAIRS = [
        ("shoulder_l", "shoulder_r"),
        ("upperarm_l", "upperarm_r"),
        ("forearm_l", "forearm_r"),
        ("hand_l", "hand_r"),
        ("upperleg_l", "upperleg_r"),
        ("lowerleg_l", "lowerleg_r"),
        ("foot_l", "foot_r"),
        ("toe_l", "toe_r"),
        ("toe_end_l", "toe_end_r"),

        # ("thumb01_l", "thumb01_r"),
        # ("thumb02_l", "thumb02_r"),
        # ("thumb03_l", "thumb03_r"),
        # ("thumb_end_l", "thumb_end_r"),
        # ("index01_l", "index01_r"),
        # ("index02_l", "index02_r"),
        # ("index03_l", "index03_r"),
        # ("index_end_l", "index_end_r"),
        # ("middle01_l", "middle01_r"),
        # ("middle02_l", "middle02_r"),
        # ("middle03_l", "middle03_r"),
        # ("middle_end_l", "middle_end_r"),
        # ("ring01_l", "ring01_r"),
        # ("ring02_l", "ring02_r"),
        # ("ring03_l", "ring03_r"),
        # ("ring_end_l", "ring_end_r"),
        # ("pinky01_l", "pinky01_r"),
        # ("pinky02_l", "pinky02_r"),
        # ("pinky03_l", "pinky03_r"),
        # ("pinky_end_l", "pinky_end_r")
    ]

    BONE_MAPPINGS = {
        # Core body
        "pelvis": "mixamorig:Hips",
        "spine001": "mixamorig:Spine",
        "spine002": "mixamorig:Spine1",
        "spine003": "mixamorig:Spine2",
        "neck": "mixamorig:Neck",
        "head": "mixamorig:Head",
        "head_end": "mixamorig:HeadTop_End",

        # Left arm chain
        "shoulder_l": "mixamorig:LeftShoulder",
        "upperarm_l": "mixamorig:LeftArm",
        "forearm_l": "mixamorig:LeftForeArm",
        "hand_l": "mixamorig:LeftHand",

        # Left hand fingers
        "index01_l": "mixamorig:LeftHandIndex1",
        "index02_l": "mixamorig:LeftHandIndex2",
        "index03_l": "mixamorig:LeftHandIndex3",
        "index_end_l": "mixamorig:LeftHandIndex4",

        "middle01_l": "mixamorig:LeftHandMiddle1",
        "middle02_l": "mixamorig:LeftHandMiddle2",
        "middle03_l": "mixamorig:LeftHandMiddle3",
        "middle_end_l": "mixamorig:LeftHandMiddle4",

        "ring01_l": "mixamorig:LeftHandRing1",
        "ring02_l": "mixamorig:LeftHandRing2",
        "ring03_l": "mixamorig:LeftHandRing3",
        "ring_end_l": "mixamorig:LeftHandRing4",

        "pinky01_l": "mixamorig:LeftHandPinky1",
        "pinky02_l": "mixamorig:LeftHandPinky2",
        "pinky03_l": "mixamorig:LeftHandPinky3",
        "pinky_end_l": "mixamorig:LeftHandPinky4",

        "thumb01_l": "mixamorig:LeftHandThumb1",
        "thumb02_l": "mixamorig:LeftHandThumb2",
        "thumb03_l": "mixamorig:LeftHandThumb3",
        "thumb_end_l": "mixamorig:LeftHandThumb4",

        # Right arm chain
        "shoulder_r": "mixamorig:RightShoulder",
        "upperarm_r": "mixamorig:RightArm",
        "forearm_r": "mixamorig:RightForeArm",
        "hand_r": "mixamorig:RightHand",

        # Right hand fingers
        "index01_r": "mixamorig:RightHandIndex1",
        "index02_r": "mixamorig:RightHandIndex2",
        "index03_r": "mixamorig:RightHandIndex3",
        "index_end_r": "mixamorig:RightHandIndex4",

        "middle01_r": "mixamorig:RightHandMiddle1",
        "middle02_r": "mixamorig:RightHandMiddle2",
        "middle03_r": "mixamorig:RightHandMiddle3",
        "middle_end_r": "mixamorig:RightHandMiddle4",

        "ring01_r": "mixamorig:RightHandRing1",
        "ring02_r": "mixamorig:RightHandRing2",
        "ring03_r": "mixamorig:RightHandRing3",
        "ring_end_r": "mixamorig:RightHandRing4",

        "pinky01_r": "mixamorig:RightHandPinky1",
        "pinky02_r": "mixamorig:RightHandPinky2",
        "pinky03_r": "mixamorig:RightHandPinky3",
        "pinky_end_r": "mixamorig:RightHandPinky4",

        "thumb01_r": "mixamorig:RightHandThumb1",
        "thumb02_r": "mixamorig:RightHandThumb2",
        "thumb03_r": "mixamorig:RightHandThumb3",
        "thumb_end_r": "mixamorig:RightHandThumb4",

        # Left leg chain
        "upperleg_l": "mixamorig:LeftUpLeg",
        "lowerleg_l": "mixamorig:LeftLeg",
        "foot_l": "mixamorig:LeftFoot",
        "toe_l": "mixamorig:LeftToeBase",
        "toe_end_l": "mixamorig:LeftToe_End",

        # Right leg chain
        "upperleg_r": "mixamorig:RightUpLeg",
        "lowerleg_r": "mixamorig:RightLeg",
        "foot_r": "mixamorig:RightFoot",
        "toe_r": "mixamorig:RightToeBase",
        "toe_end_r": "mixamorig:RightToe_End"
    }

    BONE_CONNECTIONS = {
        # Core body
        "pelvis": None,
        "spine001": "pelvis",
        "spine002": "spine001",
        "spine003": "spine002",
        "neck": "spine003",
        "head": "neck",
        "head_end": "head",

        # Left arm chain
        "shoulder_l": "spine003",
        "upperarm_l": "shoulder_l",
        "forearm_l": "upperarm_l",
        "hand_l": "forearm_l",

        # # Left hand fingers
        # "index01_l": "hand_l",
        # "index02_l": "index01_l",
        # "index03_l": "index02_l",
        # "index_end_l": "index03_l",

        # "middle01_l": "hand_l",
        # "middle02_l": "middle01_l",
        # "middle03_l": "middle02_l",
        # "middle_end_l": "middle03_l",

        # "ring01_l": "hand_l",
        # "ring02_l": "ring01_l",
        # "ring03_l": "ring02_l",
        # "ring_end_l": "ring03_l",

        # "pinky01_l": "hand_l",
        # "pinky02_l": "pinky01_l",
        # "pinky03_l": "pinky02_l",
        # "pinky_end_l": "pinky03_l",

        # "thumb01_l": "hand_l",
        # "thumb02_l": "thumb01_l",
        # "thumb03_l": "thumb02_l",
        # "thumb_end_l": "thumb03_l",

        # Right arm chain
        "shoulder_r": "spine003",
        "upperarm_r": "shoulder_r",
        "forearm_r": "upperarm_r",
        "hand_r": "forearm_r",

        # # Right hand fingers
        # "index01_r": "hand_r",
        # "index02_r": "index01_r",
        # "index03_r": "index02_r",
        # "index_end_r": "index03_r",

        # "middle01_r": "hand_r",
        # "middle02_r": "middle01_r",
        # "middle03_r": "middle02_r",
        # "middle_end_r": "middle03_r",

        # "ring01_r": "hand_r",
        # "ring02_r": "ring01_r",
        # "ring03_r": "ring02_r",
        # "ring_end_r": "ring03_r",

        # "pinky01_r": "hand_r",
        # "pinky02_r": "pinky01_r",
        # "pinky03_r": "pinky02_r",
        # "pinky_end_r": "pinky03_r",

        # "thumb01_r": "hand_r",
        # "thumb02_r": "thumb01_r",
        # "thumb03_r": "thumb02_r",
        # "thumb_end_r": "thumb03_r",

        # Left leg chain
        "upperleg_l": "pelvis",
        "lowerleg_l": "upperleg_l",
        "foot_l": "lowerleg_l",
        "toe_l": "foot_l",
        "toe_end_l": "toe_l",

        # Right leg chain
        "upperleg_r": "pelvis",
        "lowerleg_r": "upperleg_r",
        "foot_r": "lowerleg_r",
        "toe_r": "foot_r",
        "toe_end_r": "toe_r"
    }
