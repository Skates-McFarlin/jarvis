import QtQuick
import QtQuick.Controls.Basic
import Jarvis 1.0

// Small check box used in the workspace panels. The view-model owns the state: bind on and react to clicked().
AbstractButton {
    id: box

    property bool on: false
    property string tooltipText: ""

    implicitWidth: 18
    implicitHeight: 18
    hoverEnabled: true
    opacity: enabled ? 1.0 : 0.5
    Accessible.role: Accessible.CheckBox
    Accessible.checked: on
    Accessible.name: tooltipText

    background: Item {
        Rectangle {
            anchors.centerIn: parent
            width: 16
            height: 16
            radius: 4
            color: box.on ? Theme.accent : "transparent"
            border.width: box.on ? 0 : 1
            border.color: box.hovered || box.activeFocus ? Theme.accent : Theme.textMuted
        }
    }
    contentItem: Item {
        LucideIcon {
            visible: box.on
            anchors.centerIn: parent
            name: "check"
            size: 12
            color: Theme.textOnAccent
        }
    }

    ToolTip.visible: hovered && tooltipText.length > 0
    ToolTip.delay: 450
    ToolTip.text: tooltipText
}
