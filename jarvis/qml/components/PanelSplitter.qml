import QtQuick
import Jarvis 1.0

// A zero-width divider between two panels. Drag it to resize the panel beside it.
Item {
    id: splitter

    // The panel's width now; read when a drag starts.
    property int panelWidth: 0
    // +1 when the panel is on the left (drag right to widen), -1 when it is on the right.
    property int direction: 1
    readonly property bool dragging: grip.pressed

    signal resized(int width)
    signal finished()

    implicitWidth: 0
    z: 10

    Rectangle {
        x: -1
        width: 2
        height: parent.height
        color: Theme.accent
        opacity: grip.pressed ? 0.8 : (grip.containsMouse ? 0.45 : 0)
        Behavior on opacity {
            NumberAnimation { duration: Theme.animFast }
        }
    }

    MouseArea {
        id: grip

        property real pressX: 0
        property int startWidth: 0

        x: -4
        width: 8
        height: parent.height
        hoverEnabled: true
        cursorShape: Qt.SplitHCursor
        preventStealing: true

        onPressed: (mouse) => {
            pressX = mapToGlobal(mouse.x, 0).x
            startWidth = splitter.panelWidth
        }
        onPositionChanged: (mouse) => {
            if (pressed)
                splitter.resized(Math.round(startWidth + splitter.direction * (mapToGlobal(mouse.x, 0).x - pressX)))
        }
        onReleased: splitter.finished()
    }
}
