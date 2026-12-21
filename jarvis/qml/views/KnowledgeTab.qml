import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

ColumnLayout {
    spacing: 8

    // Folder & relative sync timestamp bar
    Rectangle {
        Layout.fillWidth: true
        implicitHeight: 54
        radius: Theme.radiusSm
        color: Theme.bgElevated

        RowLayout {
            anchors.fill: parent
            anchors.margins: 10
            spacing: 8

            LucideIcon {
                name: "folder"
                size: 16
                color: Theme.accent
            }

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2

                Text {
                    textFormat: Text.PlainText
                    text: WorkspaceVM.knowledgeFolderName
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    font.weight: Font.Medium
                    elide: Text.ElideRight
                    Layout.fillWidth: true

                    MouseArea {
                        id: folderHover
                        anchors.fill: parent
                        hoverEnabled: true
                    }
                    ToolTip.visible: folderHover.containsMouse && WorkspaceVM.knowledgeFolderFull.length > 0
                    ToolTip.text: WorkspaceVM.knowledgeFolderFull
                }

                Text {
                    textFormat: Text.PlainText
                    text: WorkspaceVM.knowledgeSyncLabel + " · " + WorkspaceVM.knowledgeDocCount + " docs"
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
            }

            IconButton {
                iconName: "plus"
                iconSize: 14
                buttonSize: 26
                tooltipText: "Add knowledge folder"
                onClicked: WorkspaceVM.triggerSelectKnowledgeFolder()
            }

            IconButton {
                iconName: "refresh"
                iconSize: 14
                buttonSize: 26
                tooltipText: "Sync folders"
                onClicked: WorkspaceVM.syncKnowledge()
            }
        }
    }

    // Live fillable sync progress bar
    Rectangle {
        visible: WorkspaceVM.knowledgeSyncActive || WorkspaceVM.knowledgeSyncStage === "Done"
        Layout.fillWidth: true
        implicitHeight: 42
        radius: Theme.radiusSm
        color: Theme.bgElevated
        border.width: 1
        border.color: WorkspaceVM.knowledgeSyncActive ? Theme.borderSubtle : Theme.success

        ColumnLayout {
            anchors.fill: parent
            anchors.leftMargin: 10
            anchors.rightMargin: 10
            anchors.topMargin: 6
            anchors.bottomMargin: 6
            spacing: 5

            RowLayout {
                Layout.fillWidth: true
                spacing: 6

                Text {
                    textFormat: Text.PlainText
                    text: WorkspaceVM.knowledgeSyncActive
                          ? (WorkspaceVM.knowledgeSyncStage || "Syncing…")
                          : "Sync complete"
                    color: WorkspaceVM.knowledgeSyncActive ? Theme.textSecondary : Theme.success
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    elide: Text.ElideMiddle
                    Layout.fillWidth: true
                }

                Text {
                    textFormat: Text.PlainText
                    text: Math.round(WorkspaceVM.knowledgeSyncProgress * 100) + "%"
                    color: WorkspaceVM.knowledgeSyncActive ? Theme.textMuted : Theme.success
                    font.family: Theme.fontMono
                    font.pixelSize: Theme.fontSizeXs
                }

                IconButton {
                    visible: WorkspaceVM.knowledgeSyncActive
                    iconName: "close"
                    iconSize: 10
                    buttonSize: 16
                    tooltipText: "Cancel sync"
                    onClicked: WorkspaceVM.cancelKnowledgeSync()
                }
            }

            Rectangle {
                id: syncProgressTrack
                Layout.fillWidth: true
                height: 6
                radius: 3
                color: Theme.bgCanvas
                clip: true

                Rectangle {
                    height: parent.height
                    width: Math.max(0, Math.min(parent.width, parent.width * WorkspaceVM.knowledgeSyncProgress))
                    radius: 3
                    color: WorkspaceVM.knowledgeSyncActive ? Theme.accent : Theme.success

                    Behavior on width {
                        NumberAnimation { duration: 140; easing.type: Easing.OutCubic }
                    }
                }
            }
        }
    }

    // Configured root folders (multi-folder chips with remove button)
    Flow {
        visible: WorkspaceVM.knowledgeRootCount > 0
        Layout.fillWidth: true
        spacing: 6

        Repeater {
            model: WorkspaceVM.knowledgeRoots
            delegate: Rectangle {
                required property var modelData
                height: 24
                width: Math.min(parent.width, chipRow.implicitWidth + 14)
                radius: Theme.radiusSm
                color: Theme.bgElevated
                border.width: 1
                border.color: Theme.borderSubtle

                MouseArea {
                    id: chipHover
                    anchors.fill: parent
                    hoverEnabled: true
                    acceptedButtons: Qt.NoButton
                }

                RowLayout {
                    id: chipRow
                    anchors.fill: parent
                    anchors.leftMargin: 7
                    anchors.rightMargin: 5
                    spacing: 4

                    LucideIcon {
                        name: "folder"
                        size: 11
                        color: Theme.accent
                    }

                    Text {
                        textFormat: Text.PlainText
                        text: modelData.label || ""
                        color: Theme.textPrimary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        elide: Text.ElideRight
                        Layout.maximumWidth: 160
                    }

                    IconButton {
                        iconName: "close"
                        iconSize: 10
                        buttonSize: 16
                        tooltipText: "Remove folder"
                        onClicked: {
                            if (modelData.path) {
                                WorkspaceVM.removeKnowledgeFolder(modelData.path)
                            }
                        }
                    }
                }

                ToolTip.visible: chipHover.containsMouse && (modelData.path || "").length > 0
                ToolTip.text: modelData.path || ""
            }
        }
    }

    // Single clean segmented sub-view switcher (Docs | Search | Citation)
    Rectangle {
        Layout.fillWidth: true
        implicitHeight: 30
        radius: Theme.radiusSm
        color: Theme.bgCanvas
        border.width: 1
        border.color: Theme.borderSubtle

        RowLayout {
            anchors.fill: parent
            anchors.margins: 3
            spacing: 2

            Repeater {
                model: [
                    { id: "docs", label: "Docs" },
                    { id: "search", label: "Search" },
                    { id: "citation", label: "Source" }
                ]
                delegate: AbstractButton {
                    id: subBtn
                    readonly property bool active: WorkspaceVM.knowledgeSubView === modelData.id
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    hoverEnabled: true
                    onClicked: WorkspaceVM.setKnowledgeSubView(modelData.id)

                    background: Rectangle {
                        radius: Theme.radiusSm - 2
                        color: subBtn.active ? Theme.bgElevated : (subBtn.hovered ? Theme.bgHover : "transparent")
                    }
                    contentItem: Text {
                        textFormat: Text.PlainText
                        text: modelData.label
                        color: subBtn.active ? Theme.textPrimary : Theme.textMuted
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        font.weight: subBtn.active ? Font.DemiBold : Font.Normal
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                }
            }
        }
    }

    // Search input (for Search sub-view)
    Rectangle {
        visible: WorkspaceVM.knowledgeSubView === "search"
        Layout.fillWidth: true
        Layout.preferredHeight: 32
        radius: Theme.radiusSm
        color: Theme.bgElevated
        border.width: 1
        border.color: knSearch.activeFocus ? Theme.accent : Theme.borderSubtle

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 8
            anchors.rightMargin: 8
            spacing: 6

            LucideIcon { name: "search"; size: 13; color: Theme.textMuted }

            TextInput {
                id: knSearch
                Layout.fillWidth: true
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeSm
                clip: true
                selectByMouse: true
                onAccepted: WorkspaceVM.searchKnowledge(text)
                onTextChanged: WorkspaceVM.scheduleKnowledgeSearch(text)

                Text {
                    textFormat: Text.PlainText
                    visible: knSearch.text.length === 0
                    text: "Search indexed docs..."
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    anchors.verticalCenter: parent.verticalCenter
                }
            }
        }
    }

    // Docs List (organized by top-level folder)
    Item {
        visible: WorkspaceVM.knowledgeSubView === "docs"
        Layout.fillWidth: true
        Layout.fillHeight: true

        ListView {
            anchors.fill: parent
            clip: true
            spacing: 4
            model: WorkspaceVM.knowledgeTreeRows

            delegate: Item {
                required property var modelData
                readonly property bool isFolder: modelData.kind === "folder"
                width: ListView.view.width
                height: isFolder ? 34 : 46

                // Top-level folder header row
                Rectangle {
                    visible: isFolder
                    anchors.fill: parent
                    radius: Theme.radiusSm
                    color: folderRowHover.containsMouse ? Theme.bgHover : Theme.bgCanvas
                    border.width: 1
                    border.color: Theme.borderSubtle

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 8
                        anchors.rightMargin: 8
                        spacing: 6

                        LucideIcon {
                            name: (modelData.expanded === true) ? "chevron_down" : "chevron_right"
                            size: 13
                            color: Theme.textMuted
                        }

                        LucideIcon {
                            name: "folder"
                            size: 14
                            color: (modelData.isRoot === true) ? Theme.textMuted : Theme.accent
                        }

                        Text {
                            textFormat: Text.PlainText
                            text: isFolder ? (modelData.name || "") : ""
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            font.weight: Font.DemiBold
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }

                        LucideIcon {
                            visible: isFolder && (modelData.issueCount || 0) > 0
                            name: "warning"
                            size: 12
                            color: Theme.warning
                        }

                        Text {
                            textFormat: Text.PlainText
                            text: isFolder
                                  ? ((modelData.docCount || 0) === 1
                                     ? "1 doc"
                                     : (modelData.docCount || 0) + " docs")
                                  : ""
                            color: Theme.textMuted
                            font.family: Theme.fontMono
                            font.pixelSize: Theme.fontSizeXs
                        }
                    }

                    MouseArea {
                        id: folderRowHover
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            if (isFolder && modelData.name) {
                                WorkspaceVM.toggleKnowledgeFolder(modelData.name)
                            }
                        }
                    }
                }

                // Indented document row under its top-level folder
                Item {
                    visible: !isFolder
                    anchors.fill: parent

                    Rectangle {
                        anchors.left: parent.left
                        anchors.leftMargin: 8
                        anchors.top: parent.top
                        anchors.bottom: parent.bottom
                        width: 2
                        radius: 1
                        color: Theme.borderSubtle
                    }

                    Rectangle {
                        anchors.fill: parent
                        anchors.leftMargin: 16
                        radius: Theme.radiusSm
                        color: docHover.containsMouse ? Theme.bgHover : Theme.bgElevated

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 7
                            spacing: 2

                            Text {
                                textFormat: Text.PlainText
                                text: !isFolder ? (modelData.displayPath || modelData.docPath || "") : ""
                                color: Theme.textPrimary
                                font.family: Theme.fontSans
                                font.pixelSize: Theme.fontSizeSm
                                elide: Text.ElideMiddle
                                Layout.fillWidth: true
                            }
                            Text {
                                textFormat: Text.PlainText
                                readonly property string docFlag: !isFolder ? (modelData.flag || "ok") : "ok"
                                readonly property int secCount: !isFolder ? (modelData.sectionCount || 0) : 0
                                text: secCount + " sections · " + docFlag
                                color: docFlag === "ok" ? Theme.textMuted : Theme.warning
                                font.family: Theme.fontMono
                                font.pixelSize: Theme.fontSizeXs
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }
                        }

                        MouseArea {
                            id: docHover
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                if (!isFolder && modelData.docPath) {
                                    WorkspaceVM.inspectCitation(modelData.docPath, modelData.docPath, "")
                                }
                            }
                        }

                        ToolTip.visible: docHover.containsMouse && !isFolder && (modelData.docPath || "").length > 0
                        ToolTip.text: !isFolder ? (modelData.docPath || "") : ""
                    }
                }
            }
        }

        Text {
            textFormat: Text.PlainText
            visible: WorkspaceVM.knowledgeTreeRows.length === 0
            anchors.centerIn: parent
            width: parent.width - 24
            text: "No indexed documents yet.\nAdd a folder with docs or code files to index."
            color: Theme.textMuted
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeXs
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
        }
    }

    // Search Hits List
    ListView {
        visible: WorkspaceVM.knowledgeSubView === "search"
        Layout.fillWidth: true
        Layout.fillHeight: true
        clip: true
        spacing: 6
        model: WorkspaceVM.retrievalModel

        delegate: Rectangle {
            width: ListView.view.width
            height: hitCol.implicitHeight + 16
            radius: Theme.radiusSm
            color: hitHover.containsMouse ? Theme.bgHover : Theme.bgElevated

            ColumnLayout {
                id: hitCol
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 8
                spacing: 3

                Text {
                    textFormat: Text.PlainText
                    text: model.heading
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    font.weight: Font.Medium
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
                Text {
                    textFormat: Text.PlainText
                    text: model.docPath + " · " + model.location
                    color: Theme.accent
                    font.family: Theme.fontMono
                    font.pixelSize: Theme.fontSizeXs
                    elide: Text.ElideMiddle
                    Layout.fillWidth: true
                }
                Text {
                    textFormat: Text.PlainText
                    text: model.snippet
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    wrapMode: Text.Wrap
                    maximumLineCount: 3
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
            }

            MouseArea {
                id: hitHover
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: WorkspaceVM.inspectCitation(model.heading, model.docPath, model.location)
            }
        }
    }

    // Citation / Source Passage Viewer
    Rectangle {
        visible: WorkspaceVM.knowledgeSubView === "citation"
        Layout.fillWidth: true
        Layout.fillHeight: true
        radius: Theme.radiusSm
        color: Theme.bgElevated

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 10
            spacing: 6

            Text {
                textFormat: Text.PlainText
                text: WorkspaceVM.citationTitle || "Select a citation or document"
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeBody
                font.weight: Font.DemiBold
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }

            Text {
                textFormat: Text.PlainText
                visible: WorkspaceVM.citationPath.length > 0
                text: WorkspaceVM.citationPath + (WorkspaceVM.citationLocation ? (" · " + WorkspaceVM.citationLocation) : "")
                color: Theme.accent
                font.family: Theme.fontMono
                font.pixelSize: Theme.fontSizeXs
                wrapMode: Text.WrapAnywhere
                Layout.fillWidth: true
            }

            Flickable {
                Layout.fillWidth: true
                Layout.fillHeight: true
                contentWidth: width
                contentHeight: citBody.implicitHeight
                clip: true

                TextEdit {
                    id: citBody
                    width: parent.width
                    readOnly: true
                    selectByMouse: true
                    text: WorkspaceVM.citationExcerpt
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    wrapMode: TextEdit.Wrap
                }
            }
        }
    }
}
