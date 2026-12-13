import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0

Rectangle {
    id: card

    property var permission: ({})
    property int rowIndex: -1

    signal approveClicked(string requestId)
    signal rejectClicked(string requestId)
    signal toggleDiffClicked(int row)
    signal reviewClicked(string requestId)

    readonly property string status: permission && permission.status ? permission.status : "pending"
    readonly property bool isPending: status === "pending"
    readonly property string requestId: permission && permission.requestId ? permission.requestId : ""
    readonly property var fileChanges: permission && permission.fileChanges ? permission.fileChanges : []
    // The content is reviewed and answered in the Artifacts pane, where it can be edited.
    readonly property bool hasArtifact: Boolean(permission && permission.hasArtifact)
    readonly property bool diffExpanded: Boolean(permission && permission.diffExpanded)

    implicitHeight: col.implicitHeight + 24
    radius: Theme.radiusMd
    color: Theme.bgElevated
    border.width: 1
    border.color: isPending ? Qt.alpha(Theme.warning, 0.55) : Theme.borderSubtle

    ColumnLayout {
        id: col
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 12
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            spacing: 8

            LucideIcon {
                name: "shield"
                size: 16
                color: card.isPending ? Theme.warning : (card.status === "approved" ? Theme.success : Theme.danger)
            }

            Text {
                textFormat: Text.PlainText
                text: (card.permission && card.permission.title) ? card.permission.title : "Approval Required"
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeBody
                font.weight: Font.DemiBold
                elide: Text.ElideRight
                Layout.fillWidth: true
            }

            PillBadge {
                text: card.status === "pending" ? "Pending" : (card.status === "approved" ? "Approved" : (card.status === "denied" ? "Rejected" : "Canceled"))
                tone: card.status === "pending" ? "warning" : (card.status === "approved" ? "success" : "danger")
            }
        }

        Text {
            textFormat: Text.PlainText
            visible: !card.hasArtifact && Boolean(card.permission && card.permission.summary)
            text: card.permission && card.permission.summary ? card.permission.summary : ""
            color: Theme.textSecondary
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeSm
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }

        // File change / diff preview toggle
        RowLayout {
            visible: !card.hasArtifact && (card.fileChanges.length > 0 || Boolean(card.permission && card.permission.details))
            Layout.fillWidth: true
            spacing: 6

            PillBadge {
                visible: card.fileChanges.length > 0
                text: card.fileChanges.length + (card.fileChanges.length === 1 ? " file change" : " file changes")
                iconName: "diffs"
                tone: "neutral"
            }

            PillBadge {
                text: card.diffExpanded ? "Hide Preview" : "Inspect Preview"
                iconName: card.diffExpanded ? "chevron_up" : "chevron_down"
                clickable: true
                onClicked: card.toggleDiffClicked(card.rowIndex)
            }

            Item { Layout.fillWidth: true }
        }

        // Diff / UIA action details
        Rectangle {
            visible: card.diffExpanded && !card.hasArtifact
            Layout.fillWidth: true
            implicitHeight: diffText.implicitHeight + 16
            radius: Theme.radiusSm
            color: Theme.bgCanvas
            border.width: 1
            border.color: Theme.borderSubtle

            Text {
                textFormat: Text.PlainText
                id: diffText
                anchors.fill: parent
                anchors.margins: 8
                text: {
                    var out = []
                    if (card.permission && card.permission.details) {
                        out.push(card.permission.details)
                    }
                    for (var i = 0; i < card.fileChanges.length; i++) {
                        var fc = card.fileChanges[i]
                        out.push(fc.path + " (+" + (fc.addedLines || 0) + " / -" + (fc.removedLines || 0) + ")")
                        if (fc.diffText) out.push(fc.diffText)
                    }
                    return out.join("\n")
                }
                color: Theme.textSecondary
                font.family: Theme.fontMono
                font.pixelSize: Theme.fontSizeXs
                wrapMode: Text.WrapAnywhere
            }
        }

        SmallButton {
            visible: card.hasArtifact
            text: card.isPending ? "Review in Artifacts" : "Open in Artifacts"
            tone: card.isPending ? "primary" : "neutral"
            onClicked: card.reviewClicked(card.requestId)
        }

        // Action buttons
        RowLayout {
            visible: card.isPending && !card.hasArtifact
            Layout.fillWidth: true
            spacing: 8

            Button {
                text: "Approve & Run"
                onClicked: card.approveClicked(card.requestId)
                background: Rectangle {
                    radius: Theme.radiusSm
                    color: parent.hovered ? Theme.accentHover : Theme.accent
                }
                contentItem: Text {
                    textFormat: Text.PlainText
                    text: parent.text
                    color: Theme.textOnAccent
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    font.weight: Font.DemiBold
                    leftPadding: 12
                    rightPadding: 12
                    topPadding: 5
                    bottomPadding: 5
                }
            }

            Button {
                text: "Reject"
                onClicked: card.rejectClicked(card.requestId)
                background: Rectangle {
                    radius: Theme.radiusSm
                    color: parent.hovered ? Theme.dangerSoft : "transparent"
                    border.width: 1
                    border.color: Theme.borderSubtle
                }
                contentItem: Text {
                    textFormat: Text.PlainText
                    text: parent.text
                    color: Theme.danger
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    font.weight: Font.Medium
                    leftPadding: 12
                    rightPadding: 12
                    topPadding: 5
                    bottomPadding: 5
                }
            }

            Item { Layout.fillWidth: true }
        }
    }
}
