import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0

// The tool steps of one reply. Open while the reply works, then folded into one line.
Rectangle {
    id: timeline

    property var activity: ({})
    property bool working: false

    signal toggled()

    readonly property var steps: activity && activity.items ? activity.items : []
    readonly property bool expanded: Boolean(activity && activity.expanded)
    readonly property var lastStep: steps.length > 0 ? steps[steps.length - 1] : ({})
    readonly property int failedCount: activity && activity.failed ? activity.failed : 0

    function stepIcon(status) {
        if (status === "done") return "check"
        if (status === "failed") return "error"
        return status === "stopped" ? "stop" : "tool"
    }
    function stepColor(status) {
        if (status === "done") return Theme.success
        if (status === "failed") return Theme.danger
        return status === "running" ? Theme.accent : Theme.textMuted
    }

    implicitHeight: col.implicitHeight + 12
    radius: Theme.radiusSm
    color: Theme.bgElevated
    border.width: 1
    border.color: Theme.borderSubtle

    // Replacing the list would rebuild every row and make the chat jump, so rows are only added at the end.
    ListModel { id: slots }
    onStepsChanged: syncSlots()
    Component.onCompleted: syncSlots()
    function syncSlots() {
        while (slots.count > steps.length)
            slots.remove(slots.count - 1)
        while (slots.count < steps.length)
            slots.append({ "slot": slots.count })
    }

    ColumnLayout {
        id: col
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 6
        spacing: 2

        AbstractButton {
            id: header
            objectName: "toolTimelineHeader"
            Layout.fillWidth: true
            implicitHeight: 24
            hoverEnabled: true
            Accessible.name: timeline.expanded ? "Hide tool steps" : "Show tool steps"
            onClicked: timeline.toggled()

            background: Rectangle {
                radius: Theme.radiusSm
                color: header.hovered ? Theme.bgHover : "transparent"
            }
            contentItem: RowLayout {
                spacing: 6
                LucideIcon {
                    Layout.leftMargin: 4
                    name: "tool"
                    size: 12
                    color: timeline.working ? Theme.accent : Theme.textSecondary
                }
                Text {
                    textFormat: Text.PlainText
                    text: timeline.steps.length + (timeline.steps.length === 1 ? " step" : " steps")
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    font.weight: Font.DemiBold
                }
                Text {
                    textFormat: Text.PlainText
                    visible: timeline.failedCount > 0
                    text: timeline.failedCount + " failed"
                    color: Theme.danger
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                }
                Text {
                    textFormat: Text.PlainText
                    text: timeline.expanded ? "" : (timeline.lastStep.label || "")
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
                LucideIcon {
                    Layout.rightMargin: 4
                    name: timeline.expanded ? "chevron_up" : "chevron_down"
                    size: 12
                    color: Theme.textMuted
                }
            }
        }

        Repeater {
            model: slots
            delegate: RowLayout {
                id: stepRow
                required property int index
                readonly property var step: timeline.steps[index] || ({})
                visible: timeline.expanded
                Layout.fillWidth: true
                Layout.leftMargin: 4
                Layout.rightMargin: 4
                spacing: 6

                LucideIcon {
                    name: timeline.stepIcon(stepRow.step.status)
                    size: 11
                    color: timeline.stepColor(stepRow.step.status)
                }
                Text {
                    textFormat: Text.PlainText
                    text: stepRow.step.label || ""
                    color: stepRow.step.status === "running" ? Theme.textPrimary : Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                    Layout.preferredHeight: 18
                    verticalAlignment: Text.AlignVCenter
                }
            }
        }
    }
}
