import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

Item {
    id: root

    ListView {
        id: streamView
        anchors.fill: parent
        clip: true
        spacing: 16
        topMargin: 20
        bottomMargin: 24
        boundsBehavior: Flickable.StopAtBounds
        model: ChatVM.transcriptModel

        ScrollBar.vertical: ScrollBar {
            policy: ScrollBar.AsNeeded
            onPressedChanged: streamView.followTail = !pressed && streamView.atYEnd
        }

        // Follow the newest message unless the user has scrolled up to read history.
        property bool followTail: true

        function scrollToEnd() {
            positionViewAtEnd()
            // Delegates above may resize after layout; settle once more on the next frame.
            Qt.callLater(function() { if (streamView.followTail) streamView.positionViewAtEnd() })
        }

        onMovementStarted: followTail = false
        onMovementEnded: followTail = atYEnd
        onCountChanged: if (followTail) Qt.callLater(scrollToEnd)
        onContentHeightChanged: if (followTail && !moving) Qt.callLater(positionViewAtEnd)
        onHeightChanged: if (followTail) Qt.callLater(positionViewAtEnd)

        Connections {
            target: ChatVM
            function onScrollToBottomRequested(force) {
                if (force)
                    streamView.followTail = true
                if (streamView.followTail)
                    streamView.scrollToEnd()
            }
        }

        delegate: Item {
            id: msgDelegate
            width: streamView.width
            height: outerCol.implicitHeight + 8

            readonly property bool isUser: model.sender === "user"
            readonly property string msgUid: model.uid
            readonly property int rowIndex: index
            readonly property var msgCitations: model.citations || []
            readonly property var msgBlocks: model.blocks || []
            readonly property var msgPermission: model.permission || ({})
            readonly property bool msgHasPermission: Boolean(model.hasPermission)
            readonly property bool msgIsHovered: Boolean(model.isHovered)
            readonly property bool msgIsStreaming: Boolean(model.isStreaming)
            readonly property string msgRoutingSummary: model.routingSummary || ""
            readonly property string msgText: model.text || ""

            // Track hover into Python model so recycled delegates stay stateless
            HoverHandler {
                onHoveredChanged: {
                    if (hovered) {
                        ChatVM.setHoveredUid(msgDelegate.msgUid)
                    } else if (model.isHovered) {
                        ChatVM.setHoveredUid("")
                    }
                }
            }

            ColumnLayout {
                id: outerCol
                width: Math.min(Theme.streamMaxWidth, parent.width - 32)
                anchors.horizontalCenter: parent.horizontalCenter
                spacing: 6

                // User turn: compact, subtly tinted bubble aligned right
                Item {
                    visible: msgDelegate.isUser
                    Layout.fillWidth: true
                    implicitHeight: userBubble.implicitHeight

                    Rectangle {
                        id: userBubble
                        anchors.right: parent.right
                        width: Math.min(parent.width * 0.82, Math.max(120, userText.implicitWidth + 28))
                        implicitHeight: userText.implicitHeight + 20
                        radius: Theme.radiusLg
                        color: Theme.bgUserBubble

                        TextEdit {
                            id: userText
                            anchors.fill: parent
                            anchors.margins: 12
                            readOnly: true
                            selectByMouse: true
                            text: model.text
                            color: Theme.textPrimary
                            selectionColor: Theme.accentSoft
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeBody
                            wrapMode: TextEdit.Wrap
                        }
                    }
                }

                // Assistant turn: de-boxed directly on bgCanvas
                ColumnLayout {
                    visible: !msgDelegate.isUser
                    Layout.fillWidth: true
                    spacing: 8

                    // Routing / status / citation chips row above assistant response
                    Flow {
                        visible: msgDelegate.msgRoutingSummary.length > 0 || msgDelegate.msgCitations.length > 0
                        Layout.fillWidth: true
                        spacing: 6

                        PillBadge {
                            visible: msgDelegate.msgRoutingSummary.length > 0
                            text: msgDelegate.msgRoutingSummary
                            iconName: msgDelegate.msgIsStreaming ? "sparkle" : "sources"
                            tone: msgDelegate.msgIsStreaming ? "accent" : "neutral"
                            clickable: msgDelegate.msgCitations.length > 0
                            onClicked: {
                                if (msgDelegate.msgCitations.length > 0) {
                                    var c = msgDelegate.msgCitations[0]
                                    ChatVM.openCitation(c.label || "", c.target || "", c.location || "")
                                }
                            }
                        }

                        Repeater {
                            model: msgDelegate.msgCitations
                            delegate: PillBadge {
                                text: modelData.label || modelData.target || "Source"
                                iconName: "sources"
                                tone: "neutral"
                                clickable: true
                                tooltipText: (modelData.target || "") + (modelData.location ? (" · " + modelData.location) : "")
                                onClicked: ChatVM.openCitation(
                                    modelData.label || "",
                                    modelData.target || "",
                                    modelData.location || ""
                                )
                            }
                        }
                    }

                    // Structured Markdown blocks (prose vs syntax-highlighted CodeBlock)
                    Repeater {
                        model: msgDelegate.msgBlocks
                        delegate: Loader {
                            Layout.fillWidth: true
                            readonly property var blockData: modelData
                            sourceComponent: blockData.kind === "code" ? codeBlockComp : proseBlockComp
                        }
                    }

                    // Inline Approval Card (diffs, checks, UIA action preview)
                    DiffCard {
                        visible: msgDelegate.msgHasPermission
                        Layout.fillWidth: true
                        permission: msgDelegate.msgPermission
                        rowIndex: msgDelegate.rowIndex
                        onApproveClicked: (reqId) => ChatVM.approvePermission(reqId)
                        onRejectClicked: (reqId) => ChatVM.denyPermission(reqId)
                        onToggleDiffClicked: (r) => ChatVM.togglePermissionDiff(r)
                    }
                }

                // Hover-only action bar (Edit, Copy, Regenerate) — bound to Python model.isHovered
                RowLayout {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 26
                    spacing: 4
                    opacity: model.isHovered ? 1.0 : 0.0

                    Behavior on opacity {
                        NumberAnimation { duration: Theme.animNormal; easing.type: Easing.OutCubic }
                    }

                    Item {
                        visible: msgDelegate.isUser
                        Layout.fillWidth: true
                    }

                    IconButton {
                        iconName: "copy"
                        iconSize: 13
                        buttonSize: 26
                        tooltipText: "Copy"
                        enabled: model.isHovered
                        onClicked: ChatVM.copyText(model.text)
                    }

                    IconButton {
                        visible: msgDelegate.isUser
                        iconName: "edit"
                        iconSize: 13
                        buttonSize: 26
                        tooltipText: "Edit"
                        enabled: model.isHovered
                        onClicked: ChatVM.editMessage(model.text)
                    }

                    IconButton {
                        visible: !msgDelegate.isUser && !model.isStreaming
                        iconName: "refresh"
                        iconSize: 13
                        buttonSize: 26
                        tooltipText: "Regenerate"
                        enabled: model.isHovered
                        onClicked: ChatVM.regenerateLast()
                    }

                    Item {
                        visible: !msgDelegate.isUser
                        Layout.fillWidth: true
                    }
                }
            }
        }
    }

    // Empty conversation welcome state
    ColumnLayout {
        visible: streamView.count === 0
        anchors.centerIn: parent
        width: Math.min(440, parent.width - 48)
        spacing: 12

        Rectangle {
            Layout.alignment: Qt.AlignHCenter
            width: 44
            height: 44
            radius: Theme.radiusMd
            color: Theme.accentSoft

            LucideIcon {
                anchors.centerIn: parent
                name: "sparkle"
                size: 22
                color: Theme.accent
            }
        }

        Text {
            textFormat: Text.PlainText
            Layout.fillWidth: true
            text: "How can Jarvis help?"
            color: Theme.textPrimary
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeHeading
            font.weight: Font.DemiBold
            horizontalAlignment: Text.AlignHCenter
        }

        Text {
            textFormat: Text.PlainText
            Layout.fillWidth: true
            text: "Local-first assistant with indexed project knowledge, persistent memory, and gated tool approvals."
            color: Theme.textSecondary
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeSm
            wrapMode: Text.Wrap
            horizontalAlignment: Text.AlignHCenter
        }
    }

    Component {
        id: proseBlockComp
        TextEdit {
            readOnly: true
            selectByMouse: true
            textFormat: blockData.htmlBody && blockData.htmlBody.length > 0 ? TextEdit.RichText : TextEdit.PlainText
            text: blockData.htmlBody && blockData.htmlBody.length > 0 ? blockData.htmlBody : (blockData.rawText || "")
            color: Theme.textPrimary
            selectionColor: Theme.accentSoft
            selectedTextColor: Theme.textPrimary
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeBody
            wrapMode: TextEdit.Wrap
        }
    }

    Component {
        id: codeBlockComp
        CodeBlock {
            language: blockData.language || "code"
            rawText: blockData.rawText || ""
            htmlBody: blockData.htmlBody || ""
            onCopyRequested: (codeText) => ChatVM.copyText(codeText)
        }
    }
}
