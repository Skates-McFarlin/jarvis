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
        objectName: "streamView"
        anchors.fill: parent
        clip: true
        spacing: 16
        topMargin: 20
        bottomMargin: 24
        boundsBehavior: Flickable.StopAtBounds
        model: ChatVM.transcriptModel
        // Build every message up front so contentHeight is measured, not estimated.
        // Estimated heights are what made the view jump while following a reply.
        cacheBuffer: 1000000
        // A mouse drag selects text; the wheel, the scroll bar and touch still scroll.
        acceptedButtons: Qt.NoButton

        ScrollBar.vertical: ScrollBar {
            id: streamScrollBar
            policy: ScrollBar.AsNeeded
            onPressedChanged: if (pressed) tailAnimation.stop()
        }

        // The user takes over: stop gliding so the wheel or a flick is not fought.
        onMovementStarted: tailAnimation.stop()

        // Follow the newest message unless the user has scrolled up to read history.
        property bool followTail: true
        readonly property real endY: Math.max(originY - topMargin, originY + contentHeight + bottomMargin - height)

        // Jump to the end with no animation: opening a chat, sending, resizing.
        function snapToEnd() {
            tailAnimation.stop()
            contentY = endY
        }

        // Glide to the end as a reply grows. Restarting from the current position keeps it smooth;
        // a big jump (a long paste, a burst of tokens) is not worth animating.
        function glideToEnd() {
            var gap = endY - contentY
            if (Math.abs(gap) < 1)
                return
            if (gap > height / 2) {
                snapToEnd()
                return
            }
            tailAnimation.to = endY
            tailAnimation.restart()
        }

        NumberAnimation {
            id: tailAnimation
            target: streamView
            property: "contentY"
            duration: 160
            easing.type: Easing.OutCubic
        }

        // Only the user's own scrolling (wheel, touch, scroll bar) changes follow mode. The view
        // also moves contentY itself while text above reflows, and that must not stop following.
        onContentYChanged: {
            if (moving || streamScrollBar.pressed)
                followTail = endY - contentY < 48
        }
        onCountChanged: if (followTail) Qt.callLater(snapToEnd)
        // endY moves when text reflows above as well as when content grows.
        onEndYChanged: if (followTail) glideToEnd()
        onHeightChanged: if (followTail) Qt.callLater(snapToEnd)

        Connections {
            target: ChatVM
            function onScrollToBottomRequested(force) {
                if (force) {
                    streamView.followTail = true
                    // Let new rows lay out before measuring the end.
                    Qt.callLater(streamView.snapToEnd)
                } else if (streamView.followTail) {
                    streamView.glideToEnd()
                }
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

                        SelectableText {
                            id: userText
                            anchors.fill: parent
                            anchors.margins: 12
                            textFormat: TextEdit.PlainText
                            text: model.text
                        }
                    }
                }

                // Assistant turn: de-boxed directly on bgCanvas
                ColumnLayout {
                    id: assistantColumn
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
                            clickable: msgDelegate.msgCitations.length > 0 && !msgDelegate.msgCitations[0].diff
                            onClicked: {
                                if (clickable) {
                                    var c = msgDelegate.msgCitations[0]
                                    ChatVM.openCitation(c.label || "", c.target || "", c.location || "")
                                }
                            }
                        }

                        Repeater {
                            model: msgDelegate.msgCitations
                            delegate: PillBadge {
                                text: modelData.label || modelData.target || "Source"
                                iconName: modelData.diff ? "diffs" : "sources"
                                tone: "neutral"
                                clickable: true
                                tooltipText: modelData.diff ? "Open the diff in Artifacts" : (modelData.target || "") + (modelData.location ? (" · " + modelData.location) : "")
                                onClicked: {
                                    if (modelData.diff)
                                        ArtifactVM.openText(modelData.label, modelData.diff)
                                    else
                                        ChatVM.openCitation(modelData.label || "", modelData.target || "",
                                                            modelData.location || "")
                                }
                            }
                        }
                    }

                    ToolTimeline {
                        objectName: "toolTimeline"
                        visible: steps.length > 0
                        Layout.fillWidth: true
                        activity: model.toolActivity || ({})
                        working: msgDelegate.msgIsStreaming
                        onToggled: ChatVM.toggleToolActivity(msgDelegate.rowIndex)
                    }

                    // Structured Markdown blocks (prose vs syntax-highlighted CodeBlock)
                    // Each streamed token replaces the block list. Feeding that list (or its length) to the
                    // Repeater rebuilds every block, which collapses the message's height for a frame and
                    // makes the view jump. This model only grows or shrinks at the end instead.
                    ListModel { id: blockSlots }

                    function syncBlockSlots() {
                        var wanted = msgDelegate.msgBlocks.length
                        while (blockSlots.count > wanted)
                            blockSlots.remove(blockSlots.count - 1)
                        while (blockSlots.count < wanted)
                            blockSlots.append({ "slot": blockSlots.count })
                    }

                    Connections {
                        target: msgDelegate
                        function onMsgBlocksChanged() { assistantColumn.syncBlockSlots() }
                    }
                    Component.onCompleted: syncBlockSlots()

                    Repeater {
                        model: blockSlots
                        delegate: Loader {
                            Layout.fillWidth: true
                            readonly property var blockData: msgDelegate.msgBlocks[index] || ({})
                            sourceComponent: blockData.kind === "code" ? codeBlockComp : proseBlockComp
                        }
                    }

                    // Notice for a reply that stopped at the output token limit (status set by ChatVM)
                    PillBadge {
                        visible: !msgDelegate.msgIsStreaming && model.status === "Cut off at the length limit"
                        text: "Cut off at the length limit"
                        iconName: "warning"
                        tone: "warning"
                        tooltipText: "The reply reached the output token limit and is incomplete."
                    }

                    // Inline Approval Card (diffs, checks, UIA action preview)
                    DiffCard {
                        visible: msgDelegate.msgHasPermission
                        Layout.fillWidth: true
                        permission: msgDelegate.msgPermission
                        rowIndex: msgDelegate.rowIndex
                        onApproveClicked: (reqId) => ChatVM.approvePermission(reqId)
                        onAlwaysClicked: (reqId) => ChatVM.approvePermissionAlways(reqId)
                        onRejectClicked: (reqId) => ChatVM.denyPermission(reqId)
                        onToggleDiffClicked: (r) => ChatVM.togglePermissionDiff(r)
                        onReviewClicked: (reqId) => ArtifactVM.open(reqId)
                    }
                }

                // Hover-only action bar (Edit, Copy, Regenerate) — bound to Python model.isHovered
                RowLayout {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 26
                    spacing: 4
                    opacity: model.isHovered || (!msgDelegate.isUser && model.versionCount > 1) ? 1.0 : 0.0

                    Behavior on opacity {
                        NumberAnimation { duration: Theme.animNormal; easing.type: Easing.OutCubic }
                    }

                    Item {
                        visible: msgDelegate.isUser
                        Layout.fillWidth: true
                    }

                    // Versions made by Edit or Regenerate
                    RowLayout {
                        visible: !msgDelegate.isUser && model.versionCount > 1
                        spacing: 0

                        IconButton {
                            iconName: "chevron_left"
                            iconSize: 13
                            buttonSize: 26
                            tooltipText: "Previous version"
                            enabled: model.versionNumber > 1
                            onClicked: ChatVM.switchVersion(model.uid, -1)
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: model.versionNumber + " / " + model.versionCount
                            color: Theme.textMuted
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeXs
                        }
                        IconButton {
                            iconName: "chevron_right"
                            iconSize: 13
                            buttonSize: 26
                            tooltipText: "Next version"
                            enabled: model.versionNumber < model.versionCount
                            onClicked: ChatVM.switchVersion(model.uid, 1)
                        }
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
                        onClicked: ChatVM.editMessage(model.uid)
                    }

                    IconButton {
                        visible: !msgDelegate.isUser && !model.isStreaming
                        iconName: "refresh"
                        iconSize: 13
                        buttonSize: 26
                        tooltipText: "Regenerate"
                        enabled: model.isHovered
                        onClicked: ChatVM.regenerateMessage(model.uid)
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

        // A low window, or an open command menu, leaves less room.
        Rectangle {
            visible: root.height >= 380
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
            visible: root.height >= 380
            Layout.fillWidth: true
            text: "Local-first assistant with indexed project knowledge, persistent memory, and gated tool approvals."
            color: Theme.textSecondary
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeSm
            wrapMode: Text.Wrap
            horizontalAlignment: Text.AlignHCenter
        }

        StarterCard {
            objectName: "starterCode"
            visible: root.height >= 260
            Layout.fillWidth: true
            Layout.topMargin: 6
            iconName: "code"
            text: "Code in a project folder"
            note: WorkspaceVM.codeFolderName ? "Turn on Code mode in " + WorkspaceVM.codeFolderName
                                             : "Choose a folder and turn on Code mode"
            onClicked: CodingVM.startCoding()
        }
        StarterCard {
            objectName: "starterChrome"
            visible: root.height >= 260
            Layout.fillWidth: true
            iconName: "globe"
            text: "Inspect active Chrome tab"
            note: WorkspaceVM.chromeDevConnected ? "Check layout, errors and broken images with the coding agent"
                                                 : "Chrome is not connected. Click to set it up"
            onClicked: CodingVM.startChromeInspection()
        }
        StarterCard {
            objectName: "starterKnowledge"
            visible: root.height >= 260
            Layout.fillWidth: true
            iconName: "knowledge"
            text: "Search local Knowledge"
            note: WorkspaceVM.knowledgeRootCount > 0 ? "Ask about the files you added"
                                                     : "Add a folder of documents or code first"
            onClicked: {
                if (WorkspaceVM.knowledgeRootCount > 0) {
                    ComposerVM.setCodeMode(false)
                    ComposerVM.draft("Search my knowledge for ")
                } else {
                    AppState.showWorkspaceTab("knowledge")
                }
            }
        }
    }

    Component {
        id: proseBlockComp
        SelectableText {
            textFormat: blockData.htmlBody && blockData.htmlBody.length > 0 ? TextEdit.RichText : TextEdit.PlainText
            text: blockData.htmlBody && blockData.htmlBody.length > 0 ? blockData.htmlBody : (blockData.rawText || "")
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
