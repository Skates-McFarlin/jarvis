import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

// What the coding agent is connected to and what it keeps: Chrome, MCP servers, processes, sessions and rules.
Flickable {
    id: tab

    contentWidth: width
    contentHeight: col.implicitHeight + 12
    clip: true
    boundsBehavior: Flickable.StopAtBounds
    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

    component Heading: Text {
        textFormat: Text.PlainText
        color: Theme.textMuted
        font.family: Theme.fontSans
        font.pixelSize: Theme.fontSizeXs
        font.weight: Font.DemiBold
        elide: Text.ElideRight
        Layout.fillWidth: true
    }
    component Note: Text {
        textFormat: Text.PlainText
        color: Theme.textSecondary
        font.family: Theme.fontSans
        font.pixelSize: Theme.fontSizeXs
        wrapMode: Text.Wrap
        visible: text.length > 0
        Layout.fillWidth: true
    }
    component Title: Text {
        textFormat: Text.PlainText
        color: Theme.textPrimary
        font.family: Theme.fontSans
        font.pixelSize: Theme.fontSizeSm
        font.weight: Font.Medium
        elide: Text.ElideRight
        Layout.fillWidth: true
    }
    component Card: Rectangle {
        default property alias content: cardCol.data
        Layout.fillWidth: true
        implicitHeight: cardCol.implicitHeight + 16
        radius: Theme.radiusSm
        color: Theme.bgElevated
        ColumnLayout {
            id: cardCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.margins: 8
            spacing: 5
        }
    }

    ColumnLayout {
        id: col
        width: parent.width
        spacing: 8

        // -- Chrome --------------------------------------------------------
        Heading { text: "Chrome" }
        Card {
            RowLayout {
                Layout.fillWidth: true
                Title { text: "Chrome Dev Bridge" }
                PillBadge {
                    objectName: "chromeStatePill"
                    text: CodingVM.chrome.state === "live" ? "Live" : (CodingVM.chrome.state === "waiting" ? "Waiting" : "Off")
                    tone: CodingVM.chrome.state === "live" ? "success" : (CodingVM.chrome.state === "waiting" ? "warning" : "neutral")
                }
            }
            Note { text: CodingVM.chrome.note || "" }
            Note {
                visible: CodingVM.chrome.state === "waiting"
                text: "1. In chrome://extensions, turn on Developer mode and load the extension folder unpacked.\n"
                      + "2. Copy the pairing token here.\n"
                      + "3. In the Jarvis side panel open ⋯, enter port " + CodingVM.chrome.port
                      + ", paste the token and press Save & Connect."
            }
            Flow {
                visible: CodingVM.chrome.state !== "off"
                Layout.fillWidth: true
                spacing: 6
                SmallButton {
                    text: "Copy pairing token"
                    tone: CodingVM.chrome.state === "waiting" ? "primary" : "neutral"
                    onClicked: CodingVM.copyPairingToken()
                }
                SmallButton {
                    visible: Boolean(CodingVM.chrome.hasExtension)
                    text: "Open extension folder"
                    onClicked: CodingVM.openExtensionFolder()
                }
            }
        }

        // -- MCP -----------------------------------------------------------
        RowLayout {
            Layout.fillWidth: true
            Layout.topMargin: 6
            Heading { text: "MCP servers" }
            SmallButton {
                visible: CodingVM.mcpServers.length > 0
                enabled: !CodingVM.mcpChecking
                text: CodingVM.mcpChecking ? "Checking…" : "Connect and list tools"
                onClicked: CodingVM.checkMcpServers()
            }
        }
        Note {
            text: CodingVM.mcpError || (CodingVM.mcpServers.length === 0
                  ? "None configured. Add servers under [tools.mcp_servers] in the configuration." : "")
            color: CodingVM.mcpError ? Theme.danger : Theme.textSecondary
        }
        Repeater {
            model: CodingVM.mcpServers
            delegate: Card {
                id: serverCard
                required property var modelData
                RowLayout {
                    Layout.fillWidth: true
                    Title { text: serverCard.modelData.name }
                    PillBadge {
                        text: serverCard.modelData.state === "ready" ? "Ready"
                              : (serverCard.modelData.state === "error" ? "Failed" : "Not checked")
                        tone: serverCard.modelData.state === "ready" ? "success"
                              : (serverCard.modelData.state === "error" ? "danger" : "neutral")
                    }
                }
                Note { text: serverCard.modelData.detail }
                Note { text: serverCard.modelData.error; color: Theme.danger }
                Flow {
                    visible: serverCard.modelData.tools.length > 0
                    Layout.fillWidth: true
                    spacing: 4
                    Repeater {
                        model: serverCard.modelData.tools
                        delegate: PillBadge {
                            required property var modelData
                            text: modelData.name
                            monospace: true
                            tooltipText: modelData.readOnly ? "Reads only" : "Asks for approval"
                        }
                    }
                }
            }
        }

        // -- Background processes --------------------------------------------
        Heading { text: "Background processes"; Layout.topMargin: 6 }
        Note {
            text: CodingVM.processes.length === 0
                  ? "None. Servers the coding agent starts are listed here and end with its session." : ""
        }
        Repeater {
            model: CodingVM.processes
            delegate: Card {
                id: processCard
                required property var modelData
                RowLayout {
                    Layout.fillWidth: true
                    Title { text: processCard.modelData.command; font.family: Theme.fontMono }
                    SmallButton {
                        text: processCard.modelData.running ? "Stop" : "Remove"
                        tone: processCard.modelData.running ? "danger" : "neutral"
                        onClicked: CodingVM.stopProcess(processCard.modelData.id)
                    }
                }
                Note { text: processCard.modelData.state }
                Note { text: processCard.modelData.output; font.family: Theme.fontMono; wrapMode: Text.WrapAnywhere }
            }
        }

        // -- Rules -----------------------------------------------------------
        RowLayout {
            Layout.fillWidth: true
            Layout.topMargin: 6
            Heading { text: "Always allowed in this session" }
            SmallButton {
                visible: CodingVM.rules.length > 0
                text: "Clear all"
                onClicked: CodingVM.clearRules()
            }
        }
        Note { text: CodingVM.rules.length === 0 ? "Nothing. The coding agent asks each time in Ask mode." : "" }
        Flow {
            visible: CodingVM.rules.length > 0
            Layout.fillWidth: true
            spacing: 6
            Repeater {
                model: CodingVM.rules
                delegate: PillBadge {
                    required property var modelData
                    text: modelData.label
                    iconName: "close"
                    clickable: true
                    tooltipText: "Ask again for " + modelData.label
                    onClicked: CodingVM.removeRule(modelData.id)
                }
            }
        }

        // -- Sessions ----------------------------------------------------------
        Heading { text: "Saved sessions"; Layout.topMargin: 6 }
        Note { text: CodingVM.sessions.length === 0 ? "None yet. Each coding session is saved after every turn." : "" }
        Repeater {
            model: CodingVM.sessions
            delegate: Card {
                id: sessionCard
                required property var modelData
                Title { text: sessionCard.modelData.title }
                Note { text: sessionCard.modelData.detail }
                Flow {
                    Layout.fillWidth: true
                    spacing: 6
                    SmallButton {
                        text: "Resume here"
                        enabled: !CodingVM.running
                        onClicked: CodingVM.resumeSession(sessionCard.modelData.id)
                    }
                    SmallButton {
                        text: "Copy terminal command"
                        onClicked: CodingVM.copyResumeCommand(sessionCard.modelData.id)
                    }
                }
            }
        }
    }
}
