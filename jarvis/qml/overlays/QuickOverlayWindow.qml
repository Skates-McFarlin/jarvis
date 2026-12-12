import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

// Small always-on-top window for asking about the app in front, opened by the global shortcut or "Hey Jarvis".
Window {
    id: quick
    objectName: "quickOverlay"

    // Without this, Windows hides the overlay whenever the main window is minimized or in the tray.
    transientParent: null
    visible: QuickVM.visible
    title: "Jarvis quick overlay"
    width: 560
    height: card.implicitHeight
    color: "transparent"
    // A Tool window opens without taking the focus, and stays off the taskbar.
    flags: Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool

    onActiveChanged: QuickVM.setFocused(active)
    onClosing: (close) => {
        close.accepted = false
        QuickVM.close()
    }
    onVisibleChanged: {
        if (!visible)
            return
        input.clear()
        var area = QuickVM.screenArea
        x = area[0] + Math.round((area[2] - width) / 2)
        y = area[1] + Math.round(area[3] * 0.16)
    }

    Connections {
        target: QuickVM
        function onActivateRequested() {
            quick.raise()
            quick.requestActivate()
            input.forceActiveFocus()
        }
    }

    Shortcut {
        sequence: "Escape"
        onActivated: QuickVM.close()
    }

    Rectangle {
        id: card
        anchors.fill: parent
        implicitHeight: content.implicitHeight + 24
        radius: Theme.radiusLg
        color: Theme.bgElevated
        border.width: 1
        border.color: QuickVM.voiceActive ? Theme.accent : Theme.borderStrong

        DragHandler {
            target: null
            onActiveChanged: if (active) quick.startSystemMove()
        }

        ColumnLayout {
            id: content
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.margins: 12
            spacing: 10

            RowLayout {
                Layout.fillWidth: true
                spacing: 10

                LucideIcon {
                    name: QuickVM.voiceActive ? "mic" : "sparkle"
                    size: 16
                    color: Theme.accent
                }

                TextField {
                    id: input
                    objectName: "quickInput"
                    Layout.fillWidth: true
                    padding: 0
                    background: null
                    readOnly: QuickVM.busy
                    color: Theme.textPrimary
                    placeholderText: QuickVM.voiceActive ? "Listening for your question…"
                                     : QuickVM.hasAnswer ? "Ask a follow-up…" : "Ask about what you’re looking at…"
                    placeholderTextColor: Theme.textMuted
                    selectionColor: Theme.accentSoft
                    selectedTextColor: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeBody
                    Accessible.name: "Question"
                    onAccepted: if (QuickVM.ask(text)) clear()
                }

                IconButton {
                    iconName: QuickVM.busy ? "stop" : "send"
                    iconSize: 14
                    buttonSize: 28
                    enabled: QuickVM.busy || input.text.trim().length > 0
                    tooltipText: QuickVM.busy ? "Stop" : "Send (Enter)"
                    onClicked: {
                        if (QuickVM.busy)
                            QuickVM.stop()
                        else
                            input.accepted()
                    }
                }

                IconButton {
                    iconName: "close"
                    iconSize: 14
                    buttonSize: 28
                    tooltipText: "Close (Esc)"
                    onClicked: QuickVM.close()
                }
            }

            // What goes with the question. Click one to add it or leave it out.
            Flow {
                Layout.fillWidth: true
                spacing: 6

                Repeater {
                    model: QuickVM.contextItems
                    delegate: PillBadge {
                        text: modelData.label + " · " + modelData.detail
                        iconName: modelData.on ? "check" : "plus"
                        tone: modelData.on ? "accent" : "neutral"
                        clickable: true
                        tooltipText: modelData.on ? "Sent with your question. Click to leave it out."
                                                  : "Not sent. Click to add it."
                        onClicked: QuickVM.toggleContext(modelData.kind)
                    }
                }

                PillBadge {
                    visible: QuickVM.reading || QuickVM.contextItems.length === 0
                    text: QuickVM.reading ? "Reading the window…" : "No readable text found"
                }
            }

            Text {
                textFormat: Text.PlainText
                visible: text.length > 0
                text: QuickVM.question
                color: Theme.textSecondary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeSm
                wrapMode: Text.Wrap
                maximumLineCount: 3
                elide: Text.ElideRight
                Layout.fillWidth: true
            }

            Flickable {
                id: answerView
                visible: QuickVM.hasAnswer
                Layout.fillWidth: true
                Layout.preferredHeight: Math.min(answerColumn.implicitHeight, 380)
                contentWidth: width
                contentHeight: answerColumn.implicitHeight
                boundsBehavior: Flickable.StopAtBounds
                clip: true
                ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                ColumnLayout {
                    id: answerColumn
                    width: answerView.width - 10
                    spacing: 8

                    property var blocks: QuickVM.answerBlocks

                    // Grows and shrinks at the end only, so streamed text does not rebuild every block.
                    ListModel { id: slots }
                    function syncSlots() {
                        while (slots.count > blocks.length)
                            slots.remove(slots.count - 1)
                        while (slots.count < blocks.length)
                            slots.append({ "slot": slots.count })
                    }
                    onBlocksChanged: syncSlots()

                    Repeater {
                        model: slots
                        delegate: Loader {
                            Layout.fillWidth: true
                            readonly property var blockData: answerColumn.blocks[index] || ({})
                            sourceComponent: blockData.kind === "code" ? codeBlock : proseBlock
                        }
                    }
                }
            }

            RowLayout {
                visible: QuickVM.status.length > 0 || QuickVM.notice.length > 0 || QuickVM.canOpenChat
                Layout.fillWidth: true
                spacing: 6

                Text {
                    textFormat: Text.PlainText
                    text: QuickVM.status.length > 0 ? QuickVM.status : QuickVM.notice
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                IconButton {
                    visible: QuickVM.hasAnswer && !QuickVM.busy
                    iconName: "copy"
                    iconSize: 13
                    buttonSize: 26
                    tooltipText: "Copy the answer"
                    onClicked: QuickVM.copyAnswer()
                }

                IconButton {
                    visible: QuickVM.canOpenChat
                    iconName: "external"
                    iconSize: 13
                    buttonSize: 26
                    tooltipText: "Open this chat in Jarvis"
                    onClicked: QuickVM.openInJarvis()
                }
            }
        }
    }

    Component {
        id: proseBlock
        SelectableText {
            textFormat: blockData.htmlBody ? TextEdit.RichText : TextEdit.PlainText
            text: blockData.htmlBody || blockData.rawText || ""
        }
    }

    Component {
        id: codeBlock
        CodeBlock {
            language: blockData.language || "code"
            rawText: blockData.rawText || ""
            htmlBody: blockData.htmlBody || ""
            onCopyRequested: (codeText) => ChatVM.copyText(codeText)
        }
    }
}
