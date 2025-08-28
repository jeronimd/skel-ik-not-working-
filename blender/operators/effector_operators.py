import bpy

from ...utils.helper import get_armature_from_object


class AddLocationEffector(bpy.types.Operator):
    bl_idname = "auto_poser.add_location_effector"
    bl_label = "Add Location Effector"
    bone_name: bpy.props.StringProperty()

    def execute(self, context):
        armature = get_armature_from_object(context.active_object)
        # armature = context.scene.auto_poser_stored_armature
        if not armature:
            self.report({'ERROR'}, "No armature selected")
            return {'CANCELLED'}

        auto_poser = armature.data.auto_poser
        auto_poser.location_effectors.add()
        bpy.ops.auto_poser.create_empties()
        return {'FINISHED'}


class RemoveLocationEffector(bpy.types.Operator):
    bl_idname = "auto_poser.remove_location_effector"
    bl_label = "Remove Location Effector"
    bone_name: bpy.props.StringProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        armature = get_armature_from_object(context.active_object)
        # armature = context.scene.auto_poser_stored_armature
        if not armature:
            self.report({'ERROR'}, "No armature selected")
            return {'CANCELLED'}

        auto_poser = armature.data.auto_poser
        auto_poser.location_effectors.remove(self.index)
        bpy.ops.auto_poser.create_empties()
        return {'FINISHED'}


class SelectLocationEffector(bpy.types.Operator):
    bl_idname = "auto_poser.select_location_effector"
    bl_label = "Select Location Effector"
    bone_name: bpy.props.StringProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        armature = get_armature_from_object(context.active_object)
        # armature = context.scene.auto_poser_stored_armature
        if not armature:
            self.report({'ERROR'}, "No armature selected")
            return {'CANCELLED'}

        auto_poser = armature.data.auto_poser
        current_effector = auto_poser.location_effectors[self.index]

        if current_effector.bone == "NONE":
            return {'CANCELLED'}

        bone_data = getattr(auto_poser.bones, current_effector.bone)
        bone_empty = bone_data.empty_key

        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.select_all(action='DESELECT')
        bone_empty.select_set(True)
        bpy.context.view_layer.objects.active = bone_empty

        return {'FINISHED'}


class AddRotationEffector(bpy.types.Operator):
    bl_idname = "auto_poser.add_rotation_effector"
    bl_label = "Add Rotation Effector"
    bone_name: bpy.props.StringProperty()

    def execute(self, context):
        armature = get_armature_from_object(context.active_object)
        # armature = context.scene.auto_poser_stored_armature
        if not armature:
            self.report({'ERROR'}, "No armature selected")
            return {'CANCELLED'}

        auto_poser = armature.data.auto_poser
        auto_poser.rotation_effectors.add()
        bpy.ops.auto_poser.create_empties()
        return {'FINISHED'}


class RemoveRotationEffector(bpy.types.Operator):
    bl_idname = "auto_poser.remove_rotation_effector"
    bl_label = "Remove Rotation Effector"
    bone_name: bpy.props.StringProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        armature = get_armature_from_object(context.active_object)
        # armature = context.scene.auto_poser_stored_armature
        if not armature:
            self.report({'ERROR'}, "No armature selected")
            return {'CANCELLED'}

        auto_poser = armature.data.auto_poser
        auto_poser.rotation_effectors.remove(self.index)
        bpy.ops.auto_poser.create_empties()
        return {'FINISHED'}


class SelectRotationEffector(bpy.types.Operator):
    bl_idname = "auto_poser.select_rotation_effector"
    bl_label = "Select Rotation Effector"
    bone_name: bpy.props.StringProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        armature = get_armature_from_object(context.active_object)
        # armature = context.scene.auto_poser_stored_armature
        if not armature:
            self.report({'ERROR'}, "No armature selected")
            return {'CANCELLED'}

        auto_poser = armature.data.auto_poser
        current_effector = auto_poser.rotation_effectors[self.index]

        if current_effector.bone == "NONE":
            return {'CANCELLED'}

        bone_data = getattr(auto_poser.bones, current_effector.bone)
        bone_empty = bone_data.empty_key

        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.select_all(action='DESELECT')
        bone_empty.select_set(True)
        bpy.context.view_layer.objects.active = bone_empty
        return {'FINISHED'}


class AddLookAtEffector(bpy.types.Operator):
    bl_idname = "auto_poser.add_lookat_effector"
    bl_label = "Add Look-at Effector"
    bone_name: bpy.props.StringProperty()

    def execute(self, context):
        armature = get_armature_from_object(context.active_object)
        # armature = context.scene.auto_poser_stored_armature
        if not armature:
            self.report({'ERROR'}, "No armature selected")
            return {'CANCELLED'}

        auto_poser = armature.data.auto_poser
        auto_poser.lookat_effectors.add()
        bpy.ops.auto_poser.create_empties()
        return {'FINISHED'}


class RemoveLookAtEffector(bpy.types.Operator):
    bl_idname = "auto_poser.remove_lookat_effector"
    bl_label = "Remove Look-at Effector"
    bone_name: bpy.props.StringProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        armature = get_armature_from_object(context.active_object)
        # armature = context.scene.auto_poser_stored_armature
        if not armature:
            self.report({'ERROR'}, "No armature selected")
            return {'CANCELLED'}

        auto_poser = armature.data.auto_poser

        lookat_effector = auto_poser.lookat_effectors[self.index]
        if lookat_effector.target:
            bpy.data.objects.remove(lookat_effector.target, do_unlink=True)
        auto_poser.lookat_effectors.remove(self.index)
        bpy.ops.auto_poser.create_empties()
        return {'FINISHED'}


class SelectLookAtEffector(bpy.types.Operator):
    bl_idname = "auto_poser.select_lookat_effector"
    bl_label = "Select Look-at Effector"
    bone_name: bpy.props.StringProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        armature = get_armature_from_object(context.active_object)
        # armature = context.scene.auto_poser_stored_armature
        if not armature:
            self.report({'ERROR'}, "No armature selected")
            return {'CANCELLED'}

        auto_poser = armature.data.auto_poser
        current_effector = auto_poser.lookat_effectors[self.index]

        if not current_effector.target:
            return {'CANCELLED'}

        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.select_all(action='DESELECT')
        current_effector.target.select_set(True)
        bpy.context.view_layer.objects.active = current_effector.target
        return {'FINISHED'}


class CreateSimpleLocationEffectors(bpy.types.Operator):
    bl_idname = "auto_poser.create_simple_location_effectors"
    bl_label = "Create Simple Location Effectors"
    bone_name: bpy.props.StringProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        armature = get_armature_from_object(context.active_object)
        # armature = context.scene.auto_poser_stored_armature
        if not armature:
            self.report({'ERROR'}, "No armature selected")
            return {'CANCELLED'}

        auto_poser = armature.data.auto_poser
        auto_poser.location_effectors.clear()
        for bone_name in ['pelvis', 'head', 'hand_l', 'hand_r', 'foot_l', 'foot_r']:
            effector = auto_poser.location_effectors.add()
            effector.bone = bone_name

        return {'FINISHED'}


classes = [
    AddLocationEffector,
    RemoveLocationEffector,
    SelectLocationEffector,
    AddRotationEffector,
    RemoveRotationEffector,
    SelectRotationEffector,
    AddLookAtEffector,
    RemoveLookAtEffector,
    SelectLookAtEffector,
    CreateSimpleLocationEffectors
]


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in classes:
        bpy.utils.unregister_class(cls)
