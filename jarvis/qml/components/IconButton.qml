import QtQuick
import QtQuick.Controls.Basic
import Jarvis 1.0

AbstractButton {
    id: control

    property string iconName: "sparkle"
    property int iconSize: 16
    property color iconColor: active ? Theme.accent : (hovered ? Theme.textPrimary : Theme.textSecondary)
    property bool active: false
    property string tooltipText: ""
    property int buttonSize: 30

    implicitWidth: buttonSize
    implicitHeight: buttonSize
    hoverEnabled: true

    background: Rectangle {
        radius: Theme.radiusSm
        color: control.active
               ? Theme.accentSoft
               : (control.down ? Theme.bgSelected : (control.hovered ? Theme.bgHover : "transparent"))

        Behavior on color {
            ColorAnimation { duration: Theme.animNormal; easing.type: Easing.OutCubic }
        }
    }

    contentItem: Item {
        LucideIcon {
            anchors.centerIn: parent
            name: control.iconName
            size: control.iconSize
            color: control.enabled ? control.iconColor : Theme.textMuted
        }
    }

    ToolTip.visible: hovered && tooltipText.length > 0
    ToolTip.delay: 450
    ToolTip.text: tooltipText
}
